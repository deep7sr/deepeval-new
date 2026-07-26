"""Recovering the retrieval context from a proxy request.

This is the part of the design that is genuinely awkward, and it is worth being
explicit about why.

DeepEval's ``FaithfulnessMetric`` needs three things: the ``input``, the
``actual_output``, and the ``retrieval_context`` -- the documents the answer is
supposed to be grounded in. A RAG application has all three. A *proxy* sees only
an OpenAI-shaped ``messages`` array, in which the retrieved documents have
already been flattened into a prompt. There is no standard field that says
"these bytes are the retrieved context".

So the guardrail supports two ways of getting it back, in priority order:

1. **Explicit (recommended).** The calling application passes the documents in
   the request body under ``metadata.retrieval_context`` (or ``litellm_metadata``
   for the non-chat routes). This is exact, costs nothing, and is a one-line
   change in the app.

2. **Tag extraction (fallback).** The guardrail pulls text out of delimited
   blocks in the prompt, e.g. ``<context>...</context>``. This works without any
   application change, but it only works if your prompt template actually uses
   consistent delimiters.

If neither yields anything the request is treated as "not a RAG request" and the
guardrail no-ops -- unless ``require_context`` is set, in which case a missing
context is itself a failure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .settings import GuardrailSettings

_METADATA_CONTAINERS = ("metadata", "litellm_metadata", "guardrail_config")


@dataclass
class RequestContext:
    """Everything the metric needs, pulled out of the proxy request."""

    user_input: str
    retrieval_context: List[str]
    source: str  # "metadata" | "tags" | "none"

    @property
    def has_context(self) -> bool:
        return bool(self.retrieval_context)


def _stringify_content(content: Any) -> str:
    """Flatten OpenAI message content (str, or a list of content parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif isinstance(part.get("content"), str):
                    parts.append(part["content"])
        return "\n".join(parts)
    return str(content)


def _normalise_context_value(value: Any) -> List[str]:
    """Coerce whatever the app passed into a list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        # e.g. {"doc_1": "...", "doc_2": "..."} or a single {"text": "..."} doc
        if isinstance(value.get("text"), str):
            return _normalise_context_value(value["text"])
        if isinstance(value.get("content"), str):
            return _normalise_context_value(value["content"])
        out: List[str] = []
        for item in value.values():
            out.extend(_normalise_context_value(item))
        return out
    if isinstance(value, Sequence):
        out = []
        for item in value:
            out.extend(_normalise_context_value(item))
        return out
    text = str(value).strip()
    return [text] if text else []


def extract_context_from_metadata(data: Dict[str, Any], keys: Sequence[str]) -> List[str]:
    """Look for the context under the request's metadata containers.

    Also accepts the key at the top level of the body, since OpenAI clients
    that use ``extra_body`` land things there.
    """
    for key in keys:
        if key in data:
            found = _normalise_context_value(data[key])
            if found:
                return found

    for container_name in _METADATA_CONTAINERS:
        container = data.get(container_name)
        if not isinstance(container, dict):
            continue
        for key in keys:
            if key in container:
                found = _normalise_context_value(container[key])
                if found:
                    return found
        # Support metadata.guardrail_config.retrieval_context nesting too.
        nested = container.get("guardrail_config")
        if isinstance(nested, dict):
            for key in keys:
                if key in nested:
                    found = _normalise_context_value(nested[key])
                    if found:
                        return found
    return []


def extract_context_from_messages(
    messages: Sequence[Dict[str, Any]], tags: Sequence[str]
) -> List[str]:
    """Pull ``<tag>...</tag>`` blocks out of system/user messages.

    Only system and user messages are scanned -- an assistant turn quoting a
    tag would otherwise let a previous (possibly hallucinated) answer smuggle
    itself in as ground truth.
    """
    if not tags:
        return []

    alternation = "|".join(re.escape(tag) for tag in tags)
    # Numbered variants (<document_1>, <doc-2>) are common in RAG templates.
    pattern = re.compile(
        rf"<\s*(?P<tag>{alternation})(?P<suffix>[\w\-]*)\s*(?:[^>]*)>"
        rf"(?P<body>.*?)"
        rf"<\s*/\s*(?P=tag)(?P=suffix)\s*>",
        re.IGNORECASE | re.DOTALL,
    )

    found: List[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") not in ("system", "user", "developer"):
            continue
        text = _stringify_content(message.get("content"))
        if not text:
            continue
        for match in pattern.finditer(text):
            body = match.group("body").strip()
            if body:
                found.append(body)
    return found


def extract_user_input(messages: Sequence[Dict[str, Any]], context_tags: Sequence[str]) -> str:
    """The last user turn, with any context blocks stripped back out.

    The metric's ``input`` is only used to phrase the reason string, but
    handing it a 40 KB wall of retrieved documents wastes judge tokens.
    """
    for message in reversed(list(messages)):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = _stringify_content(message.get("content"))
        if not text:
            continue
        if context_tags:
            alternation = "|".join(re.escape(tag) for tag in context_tags)
            text = re.sub(
                rf"<\s*({alternation})[\w\-]*\s*(?:[^>]*)>.*?<\s*/\s*\1[\w\-]*\s*>",
                "",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
        stripped = text.strip()
        if stripped:
            return stripped
    return ""


def build_request_context(
    data: Dict[str, Any], settings: GuardrailSettings
) -> RequestContext:
    messages = data.get("messages") or []
    if not isinstance(messages, list):
        messages = []

    retrieval_context = extract_context_from_metadata(data, settings.context_metadata_keys)
    source = "metadata" if retrieval_context else "none"

    if not retrieval_context and settings.extract_context_from_messages:
        retrieval_context = extract_context_from_messages(messages, settings.context_tags)
        if retrieval_context:
            source = "tags"

    return RequestContext(
        user_input=extract_user_input(messages, settings.context_tags),
        retrieval_context=retrieval_context,
        source=source,
    )


def response_text(response: Any) -> Optional[str]:
    """The assistant text from a ``ModelResponse``, or None if there isn't any."""
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    message = getattr(choices[0], "message", None)
    if message is None:
        return None
    content = getattr(message, "content", None)
    text = _stringify_content(content)
    return text or None


def response_has_tool_calls(response: Any) -> bool:
    choices = getattr(response, "choices", None)
    if not choices:
        return False
    message = getattr(choices[0], "message", None)
    if message is None:
        return False
    return bool(getattr(message, "tool_calls", None) or getattr(message, "function_call", None))
