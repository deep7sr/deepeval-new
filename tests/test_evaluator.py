"""Integration tests against the real FaithfulnessMetric, with a scripted judge.

These exercise the plumbing that actually breaks in practice: whether our
``DeepEvalBaseLLM`` subclass satisfies the contract DeepEval expects, and
whether the metric's internal state can be read back out reliably.
"""

import asyncio
from typing import Any, Optional, Type

import pytest
from pydantic import BaseModel

from deepeval_guardrail.evaluator import FaithfulnessEvaluator
from deepeval_guardrail.judge import OpenAICompatibleJudge


class ScriptedJudge(OpenAICompatibleJudge):
    """A judge that answers from a script instead of over HTTP.

    It subclasses the real judge so the DeepEvalBaseLLM registration,
    ``get_model_name`` and schema handling are the production ones.
    """

    def __init__(self, verdicts, delay: float = 0.0, fail_with: Optional[Exception] = None):
        super().__init__(model="scripted", api_base="http://judge.invalid/v1")
        self.verdicts = verdicts
        self.delay = delay
        self.fail_with = fail_with
        self.prompts = []

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        self.prompts.append(prompt)
        if self.fail_with is not None:
            raise self.fail_with
        if self.delay:
            await asyncio.sleep(self.delay)

        name = schema.__name__ if schema else ""
        if name == "Truths":
            return schema(truths=["Revenue in Q3 was 12M USD."])
        if name == "Claims":
            return schema(claims=[f"claim {i}" for i in range(len(self.verdicts))])
        if name == "Verdicts":
            return schema(
                verdicts=[
                    {"verdict": v, "reason": None if v == "yes" else f"claim {i} is unsupported"}
                    for i, v in enumerate(self.verdicts)
                ]
            )
        if name == "FaithfulnessScoreReason" or name == "Reason":
            return schema(reason="scripted reason")
        return "{}"


def make_evaluator(judge, **kwargs) -> FaithfulnessEvaluator:
    kwargs.setdefault("threshold", 0.7)
    return FaithfulnessEvaluator(judge=judge, **kwargs)


async def test_fully_grounded_answer_scores_one():
    evaluator = make_evaluator(ScriptedJudge(["yes", "yes", "yes"]))
    result = await evaluator.evaluate(
        user_input="What was revenue?",
        actual_output="Revenue in Q3 was 12M USD.",
        retrieval_context=["Revenue in Q3 was 12M USD."],
    )
    assert result.score == 1.0
    assert result.passed is True
    assert result.errored is False
    assert result.unsupported_claims == []


async def test_partly_ungrounded_answer_fails_and_reports_claims():
    evaluator = make_evaluator(ScriptedJudge(["yes", "no", "no"]))
    result = await evaluator.evaluate(
        user_input="What was revenue?",
        actual_output="Revenue was 12M and headcount was 900 and margin was 40%.",
        retrieval_context=["Revenue in Q3 was 12M USD."],
    )
    assert result.score == pytest.approx(1 / 3)
    assert result.passed is False
    # Claims and verdicts are positionally aligned; both failing claims surface.
    assert len(result.unsupported_claims) == 2
    assert "claim 1" in result.unsupported_claims[0]


async def test_score_at_threshold_passes():
    evaluator = make_evaluator(ScriptedJudge(["yes", "yes", "yes", "no"]), threshold=0.75)
    result = await evaluator.evaluate(
        user_input="q",
        actual_output="a",
        retrieval_context=["ctx"],
    )
    assert result.score == 0.75
    assert result.passed is True


async def test_judge_failure_is_reported_not_raised():
    evaluator = make_evaluator(ScriptedJudge([], fail_with=ConnectionError("judge is down")))
    result = await evaluator.evaluate(
        user_input="q", actual_output="a", retrieval_context=["ctx"]
    )
    assert result.errored is True
    assert result.passed is False
    assert result.score is None
    assert "ConnectionError" in result.error


async def test_judge_timeout_is_reported_not_raised():
    evaluator = make_evaluator(ScriptedJudge(["yes"], delay=0.5), timeout=0.05)
    result = await evaluator.evaluate(
        user_input="q", actual_output="a", retrieval_context=["ctx"]
    )
    assert result.errored is True
    assert "timed out" in result.error


async def test_metric_state_is_not_shared_between_concurrent_evaluations():
    """The regression this guards against: one shared metric instance would
    interleave `self.score`/`self.verdicts` writes across requests."""
    grounded = make_evaluator(ScriptedJudge(["yes", "yes", "yes", "yes"]))
    ungrounded = make_evaluator(ScriptedJudge(["no", "no", "no", "no"]))

    results = await asyncio.gather(
        *[
            grounded.evaluate(user_input="q", actual_output="a", retrieval_context=["ctx"])
            for _ in range(5)
        ],
        *[
            ungrounded.evaluate(user_input="q", actual_output="a", retrieval_context=["ctx"])
            for _ in range(5)
        ],
    )

    assert [r.score for r in results[:5]] == [1.0] * 5
    assert [r.score for r in results[5:]] == [0.0] * 5


async def test_empty_user_input_still_evaluates():
    """A continuation-style request has no user turn; it must not blow up on
    DeepEval's required-params validation."""
    evaluator = make_evaluator(ScriptedJudge(["yes"]))
    result = await evaluator.evaluate(
        user_input="", actual_output="a", retrieval_context=["ctx"]
    )
    assert result.errored is False
    assert result.score == 1.0


async def test_include_reason_false_skips_the_reason_call():
    judge = ScriptedJudge(["yes", "no"])
    evaluator = make_evaluator(judge, include_reason=False)
    result = await evaluator.evaluate(
        user_input="q", actual_output="a", retrieval_context=["ctx"]
    )
    assert result.reason is None
    # truths + claims + verdicts, and no fourth call for the reason
    assert len(judge.prompts) == 3
