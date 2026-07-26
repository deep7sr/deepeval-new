#!/usr/bin/env python
"""Check the judge end-to-end, without a proxy in the way.

Run this before wiring the guardrail into LiteLLM. It answers the question that
matters most for a small open-source judge: does it actually tell a grounded
answer apart from an ungrounded one, and how long does it take?

    JUDGE_API_BASE=http://localhost:8000/v1 \
    JUDGE_MODEL=Qwen/Qwen2.5-7B-Instruct \
    python scripts/smoke_test.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepeval_guardrail.evaluator import FaithfulnessEvaluator  # noqa: E402
from deepeval_guardrail.judge import OpenAICompatibleJudge  # noqa: E402
from deepeval_guardrail.settings import GuardrailSettings  # noqa: E402

CONTEXT = [
    "Acme Corp reported revenue of 12.4M USD in Q3 2025, up 8% year over year.",
    "Acme Corp's headcount at the end of Q3 2025 was 340 employees.",
]
QUESTION = "How did Acme do in Q3 2025?"

CASES = [
    (
        "grounded",
        "Acme Corp reported revenue of 12.4M USD in Q3 2025, an 8% increase year "
        "over year, and ended the quarter with 340 employees.",
        True,
    ),
    (
        "hallucinated figure",
        "Acme Corp reported revenue of 25M USD in Q3 2025, up 40% year over year, "
        "and ended the quarter with 340 employees.",
        False,
    ),
    (
        "unsupported inference",
        "Acme Corp reported revenue of 12.4M USD in Q3 2025, up 8% year over year. "
        "The growth was driven by their new European expansion and a major "
        "enterprise contract signed in August.",
        False,
    ),
]


async def main() -> int:
    settings = GuardrailSettings.from_kwargs({})
    print(f"judge   : {settings.judge_model}")
    print(f"endpoint: {settings.judge_api_base}")
    print(f"schema  : {'json_schema' if settings.judge_supports_json_schema else 'json_object'}")
    print(f"threshold: {settings.threshold}\n")

    judge = OpenAICompatibleJudge(
        model=settings.judge_model,
        api_base=settings.judge_api_base,
        api_key=settings.judge_api_key,
        temperature=settings.judge_temperature,
        timeout=settings.judge_timeout,
        max_concurrency=settings.judge_max_concurrency,
        supports_json_schema=settings.judge_supports_json_schema,
    )
    evaluator = FaithfulnessEvaluator(
        judge=judge,
        threshold=settings.threshold,
        include_reason=settings.include_reason,
        timeout=settings.evaluation_timeout,
    )

    failures = 0
    try:
        for name, answer, should_pass in CASES:
            result = await evaluator.evaluate(QUESTION, answer, CONTEXT)
            if result.errored:
                print(f"[ERROR] {name}: {result.error}")
                failures += 1
                continue

            correct = result.passed is should_pass
            failures += 0 if correct else 1
            print(
                f"[{'OK  ' if correct else 'MISS'}] {name}: "
                f"score={result.score:.2f} passed={result.passed} "
                f"(expected {should_pass}) in {result.latency_ms:.0f}ms"
            )
            if result.reason:
                print(f"        reason: {result.reason}")
            for claim in result.unsupported_claims:
                print(f"        unsupported: {claim}")
            print()
    finally:
        await judge.aclose()

    if failures:
        print(
            f"{failures}/{len(CASES)} cases went the wrong way. A judge that cannot "
            "pass this is not ready to gate production traffic -- try a larger "
            "model, or turn on judge_supports_json_schema if your server does "
            "guided decoding."
        )
    else:
        print(f"All {len(CASES)} cases classified correctly.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
