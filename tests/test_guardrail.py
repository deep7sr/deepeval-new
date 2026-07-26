"""End-to-end tests of the retry loop, with the judge and the model faked out."""

from typing import List, Optional

import pytest
from fastapi.exceptions import HTTPException
from litellm.types.utils import Choices, Message, ModelResponse

from deepeval_guardrail import guardrail as guardrail_module
from deepeval_guardrail.evaluator import FaithfulnessResult
from deepeval_guardrail.guardrail import DeepEvalFaithfulnessGuardrail

GROUNDED_DATA = {
    "model": "gpt-4o",
    "messages": [
        {"role": "system", "content": "<context>Revenue in Q3 was 12M USD.</context>"},
        {"role": "user", "content": "What was revenue in Q3?"},
    ],
    "metadata": {"user_api_key_hash": "hash-123"},
}


def make_response(content: str, tool_calls=None) -> ModelResponse:
    response = ModelResponse(
        id="chatcmpl-test",
        choices=[
            Choices(
                index=0,
                message=Message(role="assistant", content=content, tool_calls=tool_calls),
                finish_reason="stop",
            )
        ],
        model="gpt-4o",
        object="chat.completion",
    )
    response._hidden_params = {}
    return response


class FakeEvaluator:
    """Returns a scripted sequence of verdicts, one per evaluate() call."""

    def __init__(self, results: List[FaithfulnessResult]):
        self.results = list(results)
        self.calls: List[dict] = []

    async def evaluate(self, user_input, actual_output, retrieval_context):
        self.calls.append(
            {
                "user_input": user_input,
                "actual_output": actual_output,
                "retrieval_context": list(retrieval_context),
            }
        )
        if self.results:
            return self.results.pop(0)
        return FaithfulnessResult(score=1.0, passed=True)


def passing(score: float = 0.95) -> FaithfulnessResult:
    return FaithfulnessResult(score=score, passed=True, reason="all claims supported")


def failing(score: float = 0.3) -> FaithfulnessResult:
    return FaithfulnessResult(
        score=score,
        passed=False,
        reason="the answer invents a figure",
        unsupported_claims=["Revenue was 20M — sources say 12M"],
    )


def erroring() -> FaithfulnessResult:
    return FaithfulnessResult(score=None, passed=False, error="judge timed out after 20.0s")


def build_guardrail(evaluator=None, **settings) -> DeepEvalFaithfulnessGuardrail:
    settings.setdefault("judge_api_base", "http://judge.invalid/v1")
    instance = DeepEvalFaithfulnessGuardrail(
        guardrail_name="deepeval-faithfulness",
        event_hook="post_call",
        default_on=False,
        **settings,
    )
    if evaluator is not None:
        instance._evaluator = evaluator
    return instance


@pytest.fixture
def fake_regenerate(monkeypatch):
    """Replace the frontier-model re-call with a scripted sequence."""
    state = {"answers": [], "calls": []}

    async def _regenerate(data, messages, retry_temperature, timeout):
        state["calls"].append({"messages": list(messages), "temperature": retry_temperature})
        if not state["answers"]:
            raise AssertionError("regenerate called more times than scripted")
        answer = state["answers"].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return make_response(answer)

    monkeypatch.setattr(guardrail_module, "regenerate", _regenerate)
    return state


# --- happy path -----------------------------------------------------------


async def test_grounded_answer_passes_untouched(fake_regenerate):
    evaluator = FakeEvaluator([passing()])
    instance = build_guardrail(evaluator)
    response = make_response("Revenue in Q3 was 12M USD, per the provided source.")

    result = await instance.async_post_call_success_hook(
        data=GROUNDED_DATA, user_api_key_dict=None, response=response
    )

    # None means "leave the response alone" -- no rewrite happened.
    assert result is None
    assert len(evaluator.calls) == 1
    assert evaluator.calls[0]["retrieval_context"] == ["Revenue in Q3 was 12M USD."]
    assert fake_regenerate["calls"] == []


async def test_second_attempt_passes_and_replaces_the_response(fake_regenerate):
    evaluator = FakeEvaluator([failing(), passing()])
    fake_regenerate["answers"] = ["Revenue in Q3 was 12M USD according to the source."]
    instance = build_guardrail(evaluator)

    result = await instance.async_post_call_success_hook(
        data=GROUNDED_DATA,
        user_api_key_dict=None,
        response=make_response("Revenue in Q3 was 20M USD and rising fast."),
    )

    assert result is not None
    assert result.choices[0].message.content == (
        "Revenue in Q3 was 12M USD according to the source."
    )
    assert len(fake_regenerate["calls"]) == 1
    annotation = result._hidden_params["deepeval_faithfulness"]
    assert annotation["blocked"] is False
    assert annotation["regenerations"] == 1


async def test_correction_prompt_carries_the_unsupported_claims(fake_regenerate):
    evaluator = FakeEvaluator([failing(), passing()])
    fake_regenerate["answers"] = ["Corrected answer grounded in the source material."]
    instance = build_guardrail(evaluator)

    await instance.async_post_call_success_hook(
        data=GROUNDED_DATA,
        user_api_key_dict=None,
        response=make_response("Revenue in Q3 was 20M USD and rising fast."),
    )

    messages = fake_regenerate["calls"][0]["messages"]
    # original 2 turns + the rejected answer + the corrective instruction
    assert len(messages) == 4
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == "Revenue in Q3 was 20M USD and rising fast."
    assert messages[3]["role"] == "user"
    assert "Revenue was 20M — sources say 12M" in messages[3]["content"]
    # The original messages must not be mutated in place.
    assert len(GROUNDED_DATA["messages"]) == 2


# --- exhaustion policies ---------------------------------------------------


async def test_exhausted_returns_fallback_message(fake_regenerate):
    evaluator = FakeEvaluator([failing(), failing(), failing()])
    fake_regenerate["answers"] = ["still wrong once", "still wrong twice"]
    instance = build_guardrail(evaluator, max_retries=2, on_exhausted="fallback")

    result = await instance.async_post_call_success_hook(
        data=GROUNDED_DATA,
        user_api_key_dict=None,
        response=make_response("Revenue in Q3 was 20M USD and rising fast."),
    )

    assert result is not None
    assert result.choices[0].message.content == instance.settings.fallback_message
    # 1 original evaluation + 2 retries evaluated = 3 judge runs, 2 regenerations
    assert len(evaluator.calls) == 3
    assert len(fake_regenerate["calls"]) == 2
    assert result._hidden_params["deepeval_faithfulness"]["blocked"] is True


async def test_exhausted_can_block_with_http_error(fake_regenerate):
    evaluator = FakeEvaluator([failing()])
    instance = build_guardrail(evaluator, max_retries=0, on_exhausted="block")

    with pytest.raises(HTTPException) as excinfo:
        await instance.async_post_call_success_hook(
            data=GROUNDED_DATA,
            user_api_key_dict=None,
            response=make_response("Revenue in Q3 was 20M USD and rising fast."),
        )

    assert excinfo.value.status_code == 400
    assert excinfo.value.detail["guardrail"] == "deepeval-faithfulness"


async def test_exhausted_can_pass_the_ungrounded_answer_through(fake_regenerate):
    evaluator = FakeEvaluator([failing()])
    instance = build_guardrail(evaluator, max_retries=0, on_exhausted="pass")
    original = "Revenue in Q3 was 20M USD and rising fast."

    result = await instance.async_post_call_success_hook(
        data=GROUNDED_DATA, user_api_key_dict=None, response=make_response(original)
    )

    assert result.choices[0].message.content == original
    assert result._hidden_params["deepeval_faithfulness"]["blocked"] is False


async def test_max_retries_zero_never_regenerates(fake_regenerate):
    evaluator = FakeEvaluator([failing()])
    instance = build_guardrail(evaluator, max_retries=0)

    await instance.async_post_call_success_hook(
        data=GROUNDED_DATA,
        user_api_key_dict=None,
        response=make_response("Revenue in Q3 was 20M USD and rising fast."),
    )

    assert fake_regenerate["calls"] == []


# --- failure handling ------------------------------------------------------


async def test_judge_error_fails_open_by_default(fake_regenerate):
    evaluator = FakeEvaluator([erroring()])
    instance = build_guardrail(evaluator, on_error="open")

    result = await instance.async_post_call_success_hook(
        data=GROUNDED_DATA,
        user_api_key_dict=None,
        response=make_response("Revenue in Q3 was 20M USD and rising fast."),
    )

    assert result is None  # answer goes out unchanged
    assert fake_regenerate["calls"] == []


async def test_judge_error_can_fail_closed(fake_regenerate):
    evaluator = FakeEvaluator([erroring()])
    instance = build_guardrail(evaluator, on_error="closed", on_exhausted="fallback")

    result = await instance.async_post_call_success_hook(
        data=GROUNDED_DATA,
        user_api_key_dict=None,
        response=make_response("Revenue in Q3 was 20M USD and rising fast."),
    )

    assert result.choices[0].message.content == instance.settings.fallback_message


async def test_regeneration_failure_stops_the_loop(fake_regenerate):
    evaluator = FakeEvaluator([failing(), failing(), failing()])
    fake_regenerate["answers"] = [RuntimeError("upstream 503")]
    instance = build_guardrail(evaluator, max_retries=2, on_exhausted="fallback")

    result = await instance.async_post_call_success_hook(
        data=GROUNDED_DATA,
        user_api_key_dict=None,
        response=make_response("Revenue in Q3 was 20M USD and rising fast."),
    )

    assert result.choices[0].message.content == instance.settings.fallback_message
    assert len(evaluator.calls) == 1
    assert len(fake_regenerate["calls"]) == 1


# --- skip conditions -------------------------------------------------------


async def test_request_without_context_is_skipped(fake_regenerate):
    evaluator = FakeEvaluator([failing()])
    instance = build_guardrail(evaluator)
    data = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello there"}]}

    result = await instance.async_post_call_success_hook(
        data=data,
        user_api_key_dict=None,
        response=make_response("A long enough answer that would otherwise be evaluated."),
    )

    assert result is None
    assert evaluator.calls == []


async def test_require_context_evaluates_even_without_context(fake_regenerate):
    evaluator = FakeEvaluator([failing()])
    instance = build_guardrail(
        evaluator, require_context=True, max_retries=0, on_exhausted="fallback"
    )
    data = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello there"}]}

    result = await instance.async_post_call_success_hook(
        data=data,
        user_api_key_dict=None,
        response=make_response("A long enough answer that would otherwise be skipped."),
    )

    assert result.choices[0].message.content == instance.settings.fallback_message


async def test_short_answers_are_skipped(fake_regenerate):
    evaluator = FakeEvaluator([failing()])
    instance = build_guardrail(evaluator, min_output_chars=40)

    result = await instance.async_post_call_success_hook(
        data=GROUNDED_DATA, user_api_key_dict=None, response=make_response("12M.")
    )

    assert result is None
    assert evaluator.calls == []


async def test_tool_call_responses_are_skipped(fake_regenerate):
    evaluator = FakeEvaluator([failing()])
    instance = build_guardrail(evaluator)
    response = make_response(
        "calling a tool now, this text is long enough to be evaluated otherwise",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "search", "arguments": "{}"},
            }
        ],
    )

    result = await instance.async_post_call_success_hook(
        data=GROUNDED_DATA, user_api_key_dict=None, response=response
    )

    assert result is None
    assert evaluator.calls == []


async def test_streaming_request_is_not_double_evaluated_when_buffering(fake_regenerate):
    """With buffer_streaming on, the iterator hook owns the check."""
    evaluator = FakeEvaluator([failing()])
    instance = build_guardrail(evaluator, buffer_streaming=True)
    data = dict(GROUNDED_DATA, stream=True)

    result = await instance.async_post_call_success_hook(
        data=data,
        user_api_key_dict=None,
        response=make_response("Revenue in Q3 was 20M USD and rising fast."),
    )

    assert result is None
    assert evaluator.calls == []
