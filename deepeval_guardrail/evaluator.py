"""Running DeepEval's FaithfulnessMetric from inside a request hook.

Two things about ``FaithfulnessMetric`` matter a lot here and are easy to miss:

1. **It is stateful.** ``score``, ``reason``, ``truths``, ``claims`` and
   ``verdicts`` are instance attributes written during ``a_measure``. Sharing one
   metric object across concurrent proxy requests will interleave those writes
   and hand request A's reason to request B. This module therefore constructs a
   fresh metric per evaluation. The *judge* is shared (it is just an HTTP
   client); the metric is not.

2. **It is several LLM calls, not one.** ``a_measure`` runs truths-extraction
   and claims-extraction concurrently, then verdicts, then (if
   ``include_reason``) the reason. Budget roughly 3-4 judge calls per
   evaluation, and multiply by ``1 + max_retries``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

logger = logging.getLogger("deepeval_guardrail.evaluator")

# DeepEval phones home for anonymous usage stats and will try to push results to
# Confident AI if a key happens to be in the environment. Neither belongs in a
# proxy's request path. Set before the deepeval import so the settings singleton
# picks it up.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_DISABLE_PROGRESS_BAR", "YES")

import inspect  # noqa: E402

from deepeval.metrics import FaithfulnessMetric  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402


def _supported_measure_kwargs() -> dict:
    """Private ``a_measure`` kwargs that this DeepEval version accepts.

    The signature has drifted across releases -- 2.x takes only
    ``_show_indicator``, 4.x added ``_in_component`` and
    ``_log_metric_to_confident``. Passing an unsupported one is a TypeError, so
    we ask the signature rather than pinning a version.
    """
    wanted = {"_show_indicator": False, "_log_metric_to_confident": False}
    try:
        accepted = inspect.signature(FaithfulnessMetric.a_measure).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return {}
    return {key: value for key, value in wanted.items() if key in accepted}


_MEASURE_KWARGS = _supported_measure_kwargs()


@dataclass
class FaithfulnessResult:
    """Outcome of one faithfulness evaluation."""

    score: Optional[float]
    passed: bool
    reason: Optional[str] = None
    # Claims the judge marked as unsupported/contradicted. These are the most
    # useful thing to feed back into a corrective re-prompt.
    unsupported_claims: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    error: Optional[str] = None

    @property
    def errored(self) -> bool:
        return self.error is not None


def _collect_unsupported_claims(metric: FaithfulnessMetric) -> List[str]:
    """Pair each failing verdict with the claim it came from.

    DeepEval keeps ``claims`` and ``verdicts`` as positionally-aligned lists, so
    index i of one corresponds to index i of the other. We defend against that
    not holding rather than trusting it, since a malformed judge response can
    produce a short verdict list.
    """
    verdicts = getattr(metric, "verdicts", None) or []
    claims = getattr(metric, "claims", None) or []
    failures: List[str] = []
    for index, verdict in enumerate(verdicts):
        decision = str(getattr(verdict, "verdict", "")).strip().lower()
        if decision == "yes":
            continue
        reason = getattr(verdict, "reason", None)
        claim = claims[index] if index < len(claims) else None
        if claim and reason:
            failures.append(f"{claim} — {reason}")
        elif reason:
            failures.append(str(reason))
        elif claim:
            failures.append(str(claim))
    return failures


class FaithfulnessEvaluator:
    """Thin, concurrency-safe wrapper around ``FaithfulnessMetric``."""

    def __init__(
        self,
        judge: DeepEvalBaseLLM,
        threshold: float = 0.7,
        include_reason: bool = True,
        truths_extraction_limit: Optional[int] = None,
        timeout: float = 45.0,
    ) -> None:
        self.judge = judge
        self.threshold = threshold
        self.include_reason = include_reason
        self.truths_extraction_limit = truths_extraction_limit
        self.timeout = timeout

    def _new_metric(self) -> FaithfulnessMetric:
        return FaithfulnessMetric(
            threshold=self.threshold,
            model=self.judge,
            include_reason=self.include_reason,
            truths_extraction_limit=self.truths_extraction_limit,
            async_mode=True,
            verbose_mode=False,
        )

    async def evaluate(
        self,
        user_input: str,
        actual_output: str,
        retrieval_context: Sequence[str],
    ) -> FaithfulnessResult:
        started = time.perf_counter()
        metric = self._new_metric()
        test_case = LLMTestCase(
            # The metric requires a non-empty input; a bare continuation request
            # with no user turn would otherwise fail validation rather than
            # being evaluated.
            input=user_input or "(no user question provided)",
            actual_output=actual_output,
            retrieval_context=list(retrieval_context),
        )

        try:
            score = await asyncio.wait_for(
                metric.a_measure(test_case, **_MEASURE_KWARGS),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            elapsed = (time.perf_counter() - started) * 1000
            logger.warning("faithfulness evaluation timed out after %.0fms", elapsed)
            return FaithfulnessResult(
                score=None,
                passed=False,
                latency_ms=elapsed,
                error=f"judge timed out after {self.timeout}s",
            )
        except Exception as exc:  # judge down, malformed JSON, schema mismatch...
            elapsed = (time.perf_counter() - started) * 1000
            logger.warning("faithfulness evaluation failed: %s", exc, exc_info=True)
            return FaithfulnessResult(
                score=None,
                passed=False,
                latency_ms=elapsed,
                error=f"{type(exc).__name__}: {exc}",
            )

        elapsed = (time.perf_counter() - started) * 1000
        return FaithfulnessResult(
            score=score,
            passed=bool(score is not None and score >= self.threshold),
            reason=getattr(metric, "reason", None),
            unsupported_claims=_collect_unsupported_claims(metric),
            latency_ms=elapsed,
        )
