"""The open-source LLM-as-a-judge that DeepEval's metric runs on.

Design notes
------------

**Why a custom ``DeepEvalBaseLLM`` and not ``deepeval.models.LiteLLMModel``?**
``LiteLLMModel`` dispatches through the ``litellm`` Python package in-process.
Used from inside a LiteLLM proxy guardrail, that either re-enters the proxy over
HTTP (adding a hop, and re-triggering every ``default_on`` guardrail on the judge
call itself) or duplicates routing config. Pointing an ``AsyncOpenAI`` client
straight at the vLLM/Ollama/TGI endpoint keeps the judge on a separate, cheap
path with its own timeout and concurrency budget. If you would rather have the
judge go through the proxy for spend tracking, see the note in the README --
just make sure the judge model is excluded from this guardrail.

**Structured output.** DeepEval asks the judge for JSON matching a Pydantic
schema. Servers that implement OpenAI's ``response_format: json_schema``
(vLLM >= 0.6, SGLang, TGI) get guided decoding, which is what makes a 7B judge
usable. Servers that only do ``json_object`` (Ollama) fall back to prompt-only
JSON; DeepEval's ``trimAndLoadJson`` is fairly forgiving about the result.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional, Type

from deepeval.models import DeepEvalBaseLLM
from pydantic import BaseModel

logger = logging.getLogger("deepeval_guardrail.judge")

_JSON_ONLY_SUFFIX = (
    "\n\nRespond with a single JSON object and nothing else. "
    "Do not wrap it in a markdown code fence. Do not add commentary."
)


class OpenAICompatibleJudge(DeepEvalBaseLLM):
    """A DeepEval judge backed by any OpenAI-compatible chat endpoint.

    Works with vLLM, SGLang, TGI, llama.cpp's server, LM Studio and Ollama's
    ``/v1`` shim -- anything that speaks ``POST /chat/completions``.
    """

    def __init__(
        self,
        model: str,
        api_base: str,
        api_key: str = "not-needed",
        temperature: float = 0.0,
        timeout: float = 20.0,
        max_concurrency: int = 8,
        supports_json_schema: bool = True,
    ) -> None:
        self.model_name = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key or "not-needed"
        self.temperature = temperature
        self.timeout = timeout
        self.supports_json_schema = supports_json_schema
        # One judge evaluation fans out into several calls; without a cap a
        # burst of proxy traffic will happily open hundreds of sockets against
        # a single-replica vLLM and time everything out.
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._client: Any = None
        self._sync_client: Any = None
        super().__init__(model)

    # -- DeepEvalBaseLLM plumbing ----------------------------------------

    def load_model(self, *args: Any, **kwargs: Any) -> "OpenAICompatibleJudge":
        return self

    def get_model_name(self) -> str:
        return f"{self.model_name} (via {self.api_base})"

    # -- clients ----------------------------------------------------------

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self.api_base,
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=1,
            )
        return self._client

    @property
    def sync_client(self) -> Any:
        if self._sync_client is None:
            from openai import OpenAI

            self._sync_client = OpenAI(
                base_url=self.api_base,
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=1,
            )
        return self._sync_client

    # -- request building --------------------------------------------------

    def _build_kwargs(self, prompt: str, schema: Optional[Type[BaseModel]]) -> dict:
        content = prompt
        kwargs: dict = {
            "model": self.model_name,
            "temperature": self.temperature,
        }

        if schema is not None:
            if self.supports_json_schema:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "schema": schema.model_json_schema(),
                        "strict": True,
                    },
                }
            else:
                kwargs["response_format"] = {"type": "json_object"}
                # Weaker servers need the shape spelled out in the prompt.
                content = (
                    f"{prompt}\n\nThe JSON object must match this schema:\n"
                    f"{json.dumps(schema.model_json_schema())}{_JSON_ONLY_SUFFIX}"
                )

        kwargs["messages"] = [{"role": "user", "content": content}]
        return kwargs

    def _parse(self, raw: str, schema: Optional[Type[BaseModel]]) -> Any:
        """Return a schema instance when we can; otherwise the raw string.

        Returning the raw string on a parse miss is deliberate -- DeepEval's
        ``trimAndLoadJson`` handles fenced blocks and trailing prose better than
        a bare ``json.loads`` would, so we let it have the second attempt.
        """
        if schema is None:
            return raw
        try:
            return schema.model_validate_json(raw)
        except Exception:
            return raw

    # -- generation --------------------------------------------------------

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        async with self._semaphore:
            response = await self.client.chat.completions.create(
                **self._build_kwargs(prompt, schema)
            )
        raw = response.choices[0].message.content or ""
        return self._parse(raw, schema)

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        response = self.sync_client.chat.completions.create(
            **self._build_kwargs(prompt, schema)
        )
        raw = response.choices[0].message.content or ""
        return self._parse(raw, schema)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
