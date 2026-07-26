"""Asking the frontier model again, with the grader's objection attached.

The re-call goes through the proxy's ``llm_router`` when one exists, so model
aliases, deployment selection, retries and fallbacks all behave exactly as they
do for a normal request. Router calls do *not* pass back through
``ProxyLogging.post_call_success_hook``, so there is no risk of the guardrail
recursively triggering itself on its own retries.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("deepeval_guardrail.regeneration")

# Generation params worth carrying over to the retry. Everything else in the
# proxy request body -- metadata, guardrail config, auth, stream flags, the
# proxy's own bookkeeping keys -- is deliberately dropped.
_FORWARDED_PARAMS = (
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "response_format",
    "user",
    "reasoning_effort",
)

_CORRECTION_HEADER = (
    "Your previous answer was checked against the source material and was found "
    "to contain statements that the sources do not support."
)

_CORRECTION_RULES = (
    "Rewrite your answer so that every single statement in it is directly "
    "supported by the source material above.\n"
    "- Do not add facts, numbers, dates, names or causal claims that are not in the sources.\n"
    "- Do not infer beyond what the sources state.\n"
    "- If the sources genuinely do not contain the answer, say so plainly instead "
    "of guessing.\n"
    "- Answer the user's original question directly. Do not mention this correction, "
    "the review process, or your previous attempt."
)


def build_correction_messages(
    original_messages: Sequence[Dict[str, Any]],
    previous_answer: str,
    reason: Optional[str],
    unsupported_claims: Sequence[str],
) -> List[Dict[str, Any]]:
    """Original conversation + the rejected answer + a corrective instruction.

    Keeping the rejected answer in the transcript as a real assistant turn (as
    opposed to quoting it inside the instruction) is what lets the model treat
    this as a revision task rather than a fresh generation, which in practice
    preserves the parts of the answer that *were* grounded.
    """
    messages: List[Dict[str, Any]] = [dict(m) for m in original_messages if isinstance(m, dict)]
    messages.append({"role": "assistant", "content": previous_answer})

    parts: List[str] = [_CORRECTION_HEADER]
    if unsupported_claims:
        bullets = "\n".join(f"- {claim}" for claim in unsupported_claims[:10])
        parts.append(f"Specifically, these statements are not grounded:\n{bullets}")
    elif reason:
        parts.append(f"The reviewer's finding: {reason}")

    parts.append(_CORRECTION_RULES)
    messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


def build_retry_kwargs(
    data: Dict[str, Any],
    messages: Sequence[Dict[str, Any]],
    retry_temperature: Optional[float],
    timeout: float,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "model": data.get("model"),
        "messages": list(messages),
        "stream": False,
        "timeout": timeout,
    }
    for key in _FORWARDED_PARAMS:
        if data.get(key) is not None:
            kwargs[key] = data[key]

    if retry_temperature is not None:
        kwargs["temperature"] = retry_temperature

    # Carry the proxy's metadata so the retry's spend is attributed to the same
    # API key, team and end user as the original call, and is identifiable as a
    # guardrail retry rather than a mysterious duplicate request.
    metadata = data.get("metadata")
    if isinstance(metadata, dict):
        forwarded = dict(metadata)
        forwarded["deepeval_faithfulness_retry"] = True
        kwargs["metadata"] = forwarded

    # Tools are dropped on purpose: a corrective rewrite should produce prose,
    # and re-offering the tools invites another tool call we would then skip.
    return kwargs


async def regenerate(
    data: Dict[str, Any],
    messages: Sequence[Dict[str, Any]],
    retry_temperature: Optional[float],
    timeout: float,
) -> Any:
    """Re-run the original model. Raises on failure; the caller decides policy."""
    kwargs = build_retry_kwargs(data, messages, retry_temperature, timeout)

    router = _get_router()
    if router is not None:
        return await router.acompletion(**kwargs)

    import litellm

    logger.debug("no llm_router available, falling back to litellm.acompletion")
    return await litellm.acompletion(**kwargs)


def _get_router() -> Any:
    """The proxy's router, if we are running inside a proxy."""
    try:
        from litellm.proxy.proxy_server import llm_router

        return llm_router
    except Exception:  # not running under the proxy (tests, SDK usage)
        return None
