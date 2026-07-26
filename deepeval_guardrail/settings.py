"""Configuration for the DeepEval faithfulness guardrail.

Every value can be set three ways, in increasing order of precedence:

1. the default in this file
2. an environment variable
3. a key under ``litellm_params`` in the proxy's ``config.yaml``

LiteLLM's ``LitellmParams`` model is declared with ``extra="allow"``, so any key
you add under a guardrail's ``litellm_params`` is forwarded verbatim into the
guardrail class's ``__init__`` kwargs. ``GuardrailSettings.from_kwargs`` is what
turns those kwargs into a settings object.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional

# What to do once every regeneration attempt has still failed the metric.
#   "fallback" -> replace the answer with ``fallback_message`` (200 OK)
#   "block"    -> raise an HTTP 400 so the caller sees an explicit failure
#   "pass"     -> hand back the last (ungrounded) answer, annotated
ON_EXHAUSTED_CHOICES = ("fallback", "block", "pass")

# What to do when the judge itself errors out or times out.
#   "open"   -> let the original answer through (availability over safety)
#   "closed" -> treat it as a guardrail failure and apply ``on_exhausted``
ON_ERROR_CHOICES = ("open", "closed")


def _env(name: str) -> Optional[str]:
    value = os.environ.get(name)
    return value if value not in (None, "") else None


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _as_float(value: Any, default: float) -> float:
    if value is None:
        return default
    return float(value)


def _as_int(value: Any, default: int) -> int:
    if value is None:
        return default
    return int(value)


def _as_str_list(value: Any, default: List[str]) -> List[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item) for item in value]


@dataclass
class GuardrailSettings:
    # --- judge model (the open-source LLM-as-a-judge) --------------------
    judge_model: str = "qwen2.5-7b-instruct"
    judge_api_base: str = "http://localhost:8000/v1"
    judge_api_key: str = "not-needed"
    judge_temperature: float = 0.0
    judge_timeout: float = 20.0
    judge_max_concurrency: int = 8
    # vLLM / SGLang / TGI support OpenAI `json_schema` response_format, which
    # makes the judge's structured output reliable. Ollama and older servers
    # only do `json_object`; set this to False there and the judge falls back
    # to prompt-only JSON plus DeepEval's lenient parser.
    judge_supports_json_schema: bool = True

    # --- metric ----------------------------------------------------------
    threshold: float = 0.7
    # include_reason costs one extra judge call per evaluation. It is worth it:
    # the reason text is what the corrective re-prompt is built from.
    include_reason: bool = True
    truths_extraction_limit: Optional[int] = None
    # Total end-to-end budget for one evaluation (all internal judge calls).
    evaluation_timeout: float = 45.0

    # --- retry loop ------------------------------------------------------
    max_retries: int = 2
    # Temperature for the corrective regeneration calls. Slightly above the
    # original request's value helps the model actually change its answer.
    retry_temperature: Optional[float] = 0.2
    retry_timeout: float = 60.0

    # --- policy ----------------------------------------------------------
    on_exhausted: str = "fallback"
    on_error: str = "open"
    fallback_message: str = (
        "I could not produce an answer that is fully supported by the provided "
        "source material, so I'd rather not answer than risk giving you "
        "something inaccurate. Please rephrase your question or check the "
        "source documents directly."
    )

    # --- what to evaluate -------------------------------------------------
    # Where the retrieval context comes from. See context.py.
    context_metadata_keys: List[str] = field(
        default_factory=lambda: ["retrieval_context", "context", "documents"]
    )
    context_tags: List[str] = field(default_factory=lambda: ["context", "document", "doc"])
    extract_context_from_messages: bool = True
    # Requests with no discoverable context are not RAG requests; there is
    # nothing to be faithful to, so the guardrail no-ops on them.
    require_context: bool = False
    # Skip evaluation for trivially short answers ("Sure!", "I don't know.").
    min_output_chars: int = 40
    # Guard against pathological judge cost on very long answers. 0 = no limit.
    max_output_chars: int = 20000
    # Tool-call / function-call responses have no prose to check.
    skip_tool_calls: bool = True

    # --- streaming --------------------------------------------------------
    # LiteLLM's post_call guardrails are audit-only for streaming responses --
    # by the time they run the bytes are already on the wire. Setting this to
    # True buffers the whole stream inside the guardrail so the retry loop can
    # still work, at the cost of time-to-first-token.
    buffer_streaming: bool = False

    # --- observability ----------------------------------------------------
    # Attach score/reason/attempt count to the response's _hidden_params so it
    # surfaces in LiteLLM spend logs and OTEL traces.
    annotate_response: bool = True

    @classmethod
    def from_kwargs(cls, kwargs: Dict[str, Any]) -> "GuardrailSettings":
        """Build settings from config.yaml kwargs, falling back to env vars."""
        env_prefix = "DEEPEVAL_GUARDRAIL_"
        raw: Dict[str, Any] = {}
        for f in fields(cls):
            if f.name in kwargs and kwargs[f.name] is not None:
                raw[f.name] = kwargs[f.name]
            else:
                from_env = _env(env_prefix + f.name.upper())
                if from_env is not None:
                    raw[f.name] = from_env

        # A couple of judge fields also honour the conventional env names so
        # the guardrail drops into an existing vLLM/Ollama setup unchanged.
        raw.setdefault("judge_model", _env("JUDGE_MODEL") or cls.judge_model)
        raw.setdefault("judge_api_base", _env("JUDGE_API_BASE") or cls.judge_api_base)
        raw.setdefault("judge_api_key", _env("JUDGE_API_KEY") or cls.judge_api_key)

        settings = cls(
            judge_model=str(raw.get("judge_model", cls.judge_model)),
            judge_api_base=str(raw.get("judge_api_base", cls.judge_api_base)).rstrip("/"),
            judge_api_key=str(raw.get("judge_api_key", cls.judge_api_key)),
            judge_temperature=_as_float(raw.get("judge_temperature"), cls.judge_temperature),
            judge_timeout=_as_float(raw.get("judge_timeout"), cls.judge_timeout),
            judge_max_concurrency=_as_int(
                raw.get("judge_max_concurrency"), cls.judge_max_concurrency
            ),
            judge_supports_json_schema=_as_bool(
                raw.get("judge_supports_json_schema"), cls.judge_supports_json_schema
            ),
            threshold=_as_float(raw.get("threshold"), cls.threshold),
            include_reason=_as_bool(raw.get("include_reason"), cls.include_reason),
            truths_extraction_limit=(
                _as_int(raw["truths_extraction_limit"], 0)
                if raw.get("truths_extraction_limit") is not None
                else None
            ),
            evaluation_timeout=_as_float(raw.get("evaluation_timeout"), cls.evaluation_timeout),
            max_retries=_as_int(raw.get("max_retries"), cls.max_retries),
            retry_temperature=(
                _as_float(raw["retry_temperature"], 0.2)
                if raw.get("retry_temperature") is not None
                else None
            ),
            retry_timeout=_as_float(raw.get("retry_timeout"), cls.retry_timeout),
            on_exhausted=str(raw.get("on_exhausted", cls.on_exhausted)).lower(),
            on_error=str(raw.get("on_error", cls.on_error)).lower(),
            fallback_message=str(raw.get("fallback_message", cls.fallback_message)),
            context_metadata_keys=_as_str_list(
                raw.get("context_metadata_keys"),
                ["retrieval_context", "context", "documents"],
            ),
            context_tags=_as_str_list(raw.get("context_tags"), ["context", "document", "doc"]),
            extract_context_from_messages=_as_bool(
                raw.get("extract_context_from_messages"), cls.extract_context_from_messages
            ),
            require_context=_as_bool(raw.get("require_context"), cls.require_context),
            min_output_chars=_as_int(raw.get("min_output_chars"), cls.min_output_chars),
            max_output_chars=_as_int(raw.get("max_output_chars"), cls.max_output_chars),
            skip_tool_calls=_as_bool(raw.get("skip_tool_calls"), cls.skip_tool_calls),
            buffer_streaming=_as_bool(raw.get("buffer_streaming"), cls.buffer_streaming),
            annotate_response=_as_bool(raw.get("annotate_response"), cls.annotate_response),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.on_exhausted not in ON_EXHAUSTED_CHOICES:
            raise ValueError(
                f"on_exhausted must be one of {ON_EXHAUSTED_CHOICES}, got {self.on_exhausted!r}"
            )
        if self.on_error not in ON_ERROR_CHOICES:
            raise ValueError(f"on_error must be one of {ON_ERROR_CHOICES}, got {self.on_error!r}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold}")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.judge_max_concurrency < 1:
            raise ValueError("judge_max_concurrency must be >= 1")
