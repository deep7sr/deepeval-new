"""LiteLLM post-call guardrail: DeepEval faithfulness with corrective retries.

Where this runs
---------------
``ProxyLogging.post_call_success_hook`` invokes every registered
``CustomGuardrail`` after the upstream model responds and **before** the body is
serialised to the client. Critically, its return value replaces the response::

    guardrail_response = await callback.async_post_call_success_hook(...)
    if guardrail_response is not None:
        response = guardrail_response

That is the hook that makes "evaluate, and if it fails ask the model again" a
thing you can do in a proxy at all -- most guardrail hooks can only reject.

Streaming caveat
----------------
For streaming requests the same hook runs *after* the stream has finished and
the bytes are already on the client's wire, so it is audit-only there. To keep
the retry loop meaningful on streaming routes, set ``buffer_streaming: true``
and this guardrail will hold the chunks in
``async_post_call_streaming_iterator_hook``, evaluate the assembled answer, and
only then emit. That trades time-to-first-token for correctness; think of it as
"streaming-shaped response, non-streaming latency".
"""

from __future__ import annotations

import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Sequence

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import ModelResponse, ModelResponseStream

from .context import RequestContext, build_request_context, response_has_tool_calls, response_text
from .evaluator import FaithfulnessEvaluator, FaithfulnessResult
from .judge import OpenAICompatibleJudge
from .regeneration import build_correction_messages, regenerate
from .settings import GuardrailSettings

logger = logging.getLogger("deepeval_guardrail")

GUARDRAIL_PROVIDER = "deepeval_faithfulness"


class DeepEvalFaithfulnessGuardrail(CustomGuardrail):
    """Grounds model answers in their retrieval context, retrying when they aren't."""

    def __init__(
        self,
        guardrail_name: Optional[str] = None,
        event_hook: Optional[Any] = None,
        default_on: bool = False,
        **kwargs: Any,
    ) -> None:
        self.settings = GuardrailSettings.from_kwargs(kwargs)
        self._judge: Optional[OpenAICompatibleJudge] = None
        self._evaluator: Optional[FaithfulnessEvaluator] = None

        super().__init__(
            guardrail_name=guardrail_name or GUARDRAIL_PROVIDER,
            supported_event_hooks=[GuardrailEventHooks.post_call],
            event_hook=event_hook,
            default_on=default_on,
            **kwargs,
        )
        logger.info(
            "DeepEval faithfulness guardrail ready: judge=%s threshold=%.2f "
            "max_retries=%d on_exhausted=%s on_error=%s",
            self.settings.judge_model,
            self.settings.threshold,
            self.settings.max_retries,
            self.settings.on_exhausted,
            self.settings.on_error,
        )

    # -- lazily built collaborators ---------------------------------------

    @property
    def judge(self) -> OpenAICompatibleJudge:
        """Built on first use so proxy startup never blocks on the judge host."""
        if self._judge is None:
            self._judge = OpenAICompatibleJudge(
                model=self.settings.judge_model,
                api_base=self.settings.judge_api_base,
                api_key=self.settings.judge_api_key,
                temperature=self.settings.judge_temperature,
                timeout=self.settings.judge_timeout,
                max_concurrency=self.settings.judge_max_concurrency,
                supports_json_schema=self.settings.judge_supports_json_schema,
            )
        return self._judge

    @property
    def evaluator(self) -> FaithfulnessEvaluator:
        if self._evaluator is None:
            self._evaluator = FaithfulnessEvaluator(
                judge=self.judge,
                threshold=self.settings.threshold,
                include_reason=self.settings.include_reason,
                truths_extraction_limit=self.settings.truths_extraction_limit,
                timeout=self.settings.evaluation_timeout,
            )
        return self._evaluator

    # -- LiteLLM hooks -----------------------------------------------------

    async def async_post_call_success_hook(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        response: Any,
    ) -> Any:
        """Non-streaming path. Returning a response replaces the one sent out."""
        if not isinstance(response, ModelResponse):
            return None

        # With buffer_streaming on, the streaming iterator hook already did the
        # work; LiteLLM's deferred audit pass would otherwise re-evaluate the
        # assembled response and pay for the judge twice.
        if self.settings.buffer_streaming and data.get("stream"):
            return None

        if data.get("stream") and not self.settings.buffer_streaming:
            logger.debug(
                "streaming request %s: post_call guardrails are audit-only, "
                "the retry loop cannot rewrite an already-delivered response. "
                "Set buffer_streaming: true to change that.",
                data.get("litellm_call_id"),
            )

        return await self._enforce(data=data, response=response)

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: Any,
        request_data: dict,
    ) -> AsyncGenerator[Any, None]:
        """Buffered streaming path (opt-in via ``buffer_streaming``)."""
        if not self.settings.buffer_streaming:
            async for chunk in response:
                yield chunk
            return

        from litellm.llms.base_llm.base_model_iterator import (
            convert_model_response_to_streaming,
        )
        from litellm.main import stream_chunk_builder

        buffered: List[ModelResponseStream] = []
        passthrough = False
        try:
            async for chunk in response:
                if passthrough:
                    yield chunk
                elif isinstance(chunk, ModelResponseStream):
                    buffered.append(chunk)
                else:
                    # Raw SSE bytes or a /v1/responses event -- a shape we
                    # cannot reassemble. Flush what we have and get out of the
                    # way rather than corrupting the stream.
                    logger.warning(
                        "unbufferable chunk type %s in stream; skipping faithfulness check",
                        type(chunk).__name__,
                    )
                    for pending in buffered:
                        yield pending
                    buffered = []
                    passthrough = True
                    yield chunk

            if passthrough or not buffered:
                return

            assembled = stream_chunk_builder(
                chunks=buffered, messages=request_data.get("messages")
            )
            if not isinstance(assembled, ModelResponse):
                for pending in buffered:
                    yield pending
                return

            checked = await self._enforce(data=request_data, response=assembled)
            yield convert_model_response_to_streaming(checked or assembled)
        except Exception as exc:
            # A guardrail bug must not eat the user's answer. Anything that is
            # not an explicit block gets the original content back.
            from fastapi.exceptions import HTTPException

            if isinstance(exc, HTTPException):
                raise
            logger.exception("buffered streaming guardrail failed: %s", exc)
            for pending in buffered:
                yield pending

    # -- core loop ---------------------------------------------------------

    async def _enforce(self, data: dict, response: ModelResponse) -> Optional[ModelResponse]:
        started = time.perf_counter()
        request_context = build_request_context(data, self.settings)

        skip_reason = self._should_skip(response, request_context)
        if skip_reason is not None:
            logger.debug("skipping faithfulness check: %s", skip_reason)
            self._log_guardrail_information(
                data,
                {"skipped": skip_reason, "context_source": request_context.source},
                status="not_run",
                duration=time.perf_counter() - started,
            )
            return None

        answer = response_text(response) or ""
        current = response
        attempts: List[Dict[str, Any]] = []

        for attempt in range(self.settings.max_retries + 1):
            result = await self.evaluator.evaluate(
                user_input=request_context.user_input,
                actual_output=answer,
                retrieval_context=request_context.retrieval_context,
            )
            attempts.append(
                {
                    "attempt": attempt,
                    "score": result.score,
                    "passed": result.passed,
                    "reason": result.reason,
                    "judge_latency_ms": round(result.latency_ms, 1),
                    "error": result.error,
                }
            )

            if result.errored:
                return self._handle_judge_error(
                    data=data,
                    response=current,
                    result=result,
                    attempts=attempts,
                    started=started,
                    context=request_context,
                )

            if result.passed:
                logger.info(
                    "faithfulness passed on attempt %d (score=%.2f)", attempt, result.score or 0.0
                )
                self._annotate(current, attempts, request_context, blocked=False)
                self._log_guardrail_information(
                    data,
                    self._log_payload(attempts, request_context, outcome="passed"),
                    status="success",
                    duration=time.perf_counter() - started,
                )
                return current if attempt > 0 else None

            if attempt >= self.settings.max_retries:
                break

            logger.info(
                "faithfulness failed on attempt %d (score=%s), regenerating",
                attempt,
                result.score,
            )
            regenerated = await self._try_regenerate(data, request_context, answer, result)
            if regenerated is None:
                attempts.append({"attempt": attempt + 1, "error": "regeneration_failed"})
                break
            current = regenerated
            answer = response_text(current) or ""

        return self._handle_exhausted(
            data=data,
            response=current,
            attempts=attempts,
            started=started,
            context=request_context,
        )

    # -- decisions ---------------------------------------------------------

    def _should_skip(self, response: ModelResponse, context: RequestContext) -> Optional[str]:
        if self.settings.skip_tool_calls and response_has_tool_calls(response):
            return "response is a tool call"

        text = response_text(response)
        if not text:
            return "response has no text content"

        if not context.has_context:
            if self.settings.require_context:
                return None  # fall through: missing context is itself a failure
            return "no retrieval context found on the request"

        if len(text) < self.settings.min_output_chars:
            return f"response shorter than min_output_chars ({len(text)})"

        if self.settings.max_output_chars and len(text) > self.settings.max_output_chars:
            return f"response longer than max_output_chars ({len(text)})"

        return None

    async def _try_regenerate(
        self,
        data: dict,
        context: RequestContext,
        previous_answer: str,
        result: FaithfulnessResult,
    ) -> Optional[ModelResponse]:
        try:
            messages = build_correction_messages(
                original_messages=data.get("messages") or [],
                previous_answer=previous_answer,
                reason=result.reason,
                unsupported_claims=result.unsupported_claims,
            )
            regenerated = await regenerate(
                data=data,
                messages=messages,
                retry_temperature=self.settings.retry_temperature,
                timeout=self.settings.retry_timeout,
            )
        except Exception as exc:
            logger.warning("corrective regeneration failed: %s", exc, exc_info=True)
            return None

        if not isinstance(regenerated, ModelResponse) or not response_text(regenerated):
            logger.warning("corrective regeneration returned an unusable response")
            return None
        return regenerated

    def _handle_judge_error(
        self,
        data: dict,
        response: ModelResponse,
        result: FaithfulnessResult,
        attempts: Sequence[Dict[str, Any]],
        started: float,
        context: RequestContext,
    ) -> Optional[ModelResponse]:
        if self.settings.on_error == "open":
            logger.warning("judge unavailable (%s); failing open", result.error)
            self._log_guardrail_information(
                data,
                self._log_payload(attempts, context, outcome="judge_error_failed_open"),
                status="guardrail_failed_to_respond",
                duration=time.perf_counter() - started,
            )
            return None

        logger.error("judge unavailable (%s); failing closed", result.error)
        return self._handle_exhausted(
            data=data,
            response=response,
            attempts=attempts,
            started=started,
            context=context,
            outcome="judge_error_failed_closed",
        )

    def _handle_exhausted(
        self,
        data: dict,
        response: ModelResponse,
        attempts: Sequence[Dict[str, Any]],
        started: float,
        context: RequestContext,
        outcome: str = "exhausted",
    ) -> Optional[ModelResponse]:
        duration = time.perf_counter() - started
        policy = self.settings.on_exhausted
        payload = self._log_payload(attempts, context, outcome=f"{outcome}:{policy}")

        if policy == "block":
            self._log_guardrail_information(
                data, payload, status="guardrail_intervened", duration=duration
            )
            from fastapi.exceptions import HTTPException

            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Response failed the faithfulness guardrail.",
                    "guardrail": self.guardrail_name,
                    "attempts": list(attempts),
                },
            )

        if policy == "pass":
            logger.warning("faithfulness exhausted; passing the ungrounded answer through")
            self._annotate(response, attempts, context, blocked=False)
            self._log_guardrail_information(
                data, payload, status="guardrail_failed_to_respond", duration=duration
            )
            return response

        # policy == "fallback"
        logger.warning("faithfulness exhausted; substituting the fallback message")
        message = self.render_violation_message(
            self.settings.fallback_message,
            context={"guardrail_name": self.guardrail_name},
        )
        self._replace_content(response, message)
        self._annotate(response, attempts, context, blocked=True)
        self._log_guardrail_information(
            data, payload, status="guardrail_intervened", duration=duration
        )
        return response

    # -- response mutation / observability ---------------------------------

    @staticmethod
    def _replace_content(response: ModelResponse, text: str) -> None:
        for choice in response.choices:
            message = getattr(choice, "message", None)
            if message is not None:
                message.content = text
                # Downstream clients branch on finish_reason; leaving "stop" is
                # the honest value since we are handing back a complete answer.
                choice.finish_reason = "stop"

    def _annotate(
        self,
        response: ModelResponse,
        attempts: Sequence[Dict[str, Any]],
        context: RequestContext,
        blocked: bool,
    ) -> None:
        if not self.settings.annotate_response:
            return
        hidden = getattr(response, "_hidden_params", None)
        if not isinstance(hidden, dict):
            return
        scores = [a.get("score") for a in attempts if a.get("score") is not None]
        hidden["deepeval_faithfulness"] = {
            "guardrail": self.guardrail_name,
            "blocked": blocked,
            "regenerations": max(len(attempts) - 1, 0),
            "final_score": scores[-1] if scores else None,
            "threshold": self.settings.threshold,
            "context_source": context.source,
            "context_chunks": len(context.retrieval_context),
        }

    def _log_payload(
        self,
        attempts: Sequence[Dict[str, Any]],
        context: RequestContext,
        outcome: str,
    ) -> Dict[str, Any]:
        return {
            "outcome": outcome,
            "threshold": self.settings.threshold,
            "judge_model": self.settings.judge_model,
            "context_source": context.source,
            "context_chunks": len(context.retrieval_context),
            "attempts": list(attempts),
        }

    def _log_guardrail_information(
        self,
        data: dict,
        payload: Dict[str, Any],
        status: str,
        duration: float,
    ) -> None:
        """Surface the verdict in LiteLLM spend logs / OTEL traces."""
        try:
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response=payload,
                request_data=data,
                guardrail_status=status,  # type: ignore[arg-type]
                guardrail_provider=GUARDRAIL_PROVIDER,
                duration=duration,
                event_type=GuardrailEventHooks.post_call,
            )
        except Exception as exc:
            logger.debug("could not record guardrail logging information: %s", exc)


# LiteLLM's config.yaml resolves `guardrail: <module>.<attr>`; this alias keeps
# that line short: `guardrail: deepeval_guardrail.guardrail.faithfulness_guardrail`
faithfulness_guardrail = DeepEvalFaithfulnessGuardrail

__all__ = ["DeepEvalFaithfulnessGuardrail", "faithfulness_guardrail"]
