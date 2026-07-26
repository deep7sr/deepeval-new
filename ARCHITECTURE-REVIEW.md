# RAG guardrails on LiteLLM — architecture review

Review of `rag-guardrails-handoff (1).md` against the LiteLLM source
(`litellm==1.93.0`), the LiteLLM docs repo (`BerriAI/litellm-docs`, July 2026),
and the deepeval source (`confident-ai/deepeval`, main).

Verdict: **the hook choice is right, the surrounding assumptions are not.**
Three of the four "open decisions" resolve to *no*, and there are five
production hazards the handoff does not mention. Nothing here requires
abandoning the design — but the rollout order should change, and the retry
loop should not be in v1.

---

## 1. What the handoff gets right (verified against source)

| Claim | Verdict | Evidence |
|---|---|---|
| Faithfulness must run in `async_post_call_success_hook`, not pre-call | Correct | `actual_output` only exists post-generation |
| A post-call guardrail can *replace* the response | Correct | `litellm/proxy/utils.py:2315` — `if guardrail_response is not None: response = guardrail_response`, and that `response` is what the endpoint returns |
| Post-call guardrails on streaming are audit-only | Correct *as stated*, but see §4.G | `common_request_processing.py:2324` — comment: "This is audit-only — content has already been delivered to the client" |
| Each guardrail needs its own `guardrail_name` entry in `config.yaml` for per-key/team attachment | Correct | Enterprise: `/key/generate` with `guardrails: [...]`, guardrail policies, tag-based modes |
| Extractor must never raise; degrade to "no context found" | Correct, and matches LiteLLM's own convention | `llm_as_a_judge` fails open on judge error and records `guardrail_failed_to_respond` |
| deepeval decomposes faithfulness into multiple LLM calls deliberately | Correct | `a_measure` = truths ‖ claims → verdicts → reason (4 calls) |

Registration shape is also as the handoff assumes:

```yaml
guardrails:
  - guardrail_name: "rag-faithfulness"
    litellm_params:
      guardrail: rag_faithfulness_guardrail.RagFaithfulnessGuardrail
      mode: "post_call"
```

---

## 2. Blocking problems

### 2.1 The Groq free tier cannot run this. Not "needs sampling" — cannot.

Free tier (org-wide, not per-key): **30 RPM, 6,000 TPM, 14,400 requests/day.**

Per guarded request this design issues:

- 1 extraction call (carries the full prompt blob)
- 4 faithfulness calls: truths (carries retrieval context), claims (carries the
  answer), verdicts (carries both), reason
- ×3 if the retry loop fires, plus 2 extra generation calls

A typical RAG prompt is 2–5K tokens of context. Each of those calls re-sends
it. Realistic floor is **15–25K tokens per guarded request**. At 6K TPM that is
roughly **one guarded request every three to four minutes.**

The failure mode is worse than slow. A rate-limited judge means the guardrail
fails open, which means the guardrail silently does nothing while appearing
attached in the Admin UI. That is the worst possible state for a safety control.

**Required:** paid Groq (Developer tier or above), or a self-hosted judge on
your own GPU, or a different judge provider. Decide before writing code — this
changes the cost model, not just a config value.

### 2.2 "Gemma 4 on Groq" is unverified, and Gemma 2 on Groq breaks the extractor

Groq's production catalog as of mid-2026 lists `gemma2-9b-it`,
`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.6-27b` — Gemma 4 is
not confirmed. Gemma 4 itself is real (Google, 2026-04-02, Apache 2.0, sizes
E2B/E4B/12B/26B-A4B/31B), but "available on Groq" is an assumption in the
handoff, not a fact.

More important: **`gemma2-9b-it` does not support Groq structured outputs**
(`response_format: {"type": "json_schema"}`). Only newer models do, and
constrained decoding (`strict: true`) is narrower still. This matters because
deepeval's `LiteLLMModel` passes a **pydantic schema object** straight into
`response_format`:

```python
# deepeval/models/llms/litellm_model.py
params = self._completion_params(self._build_content(prompt))
if schema:
    params["response_format"] = schema
response = await acompletion(**params)
```

A judge without json_schema support degrades to best-effort JSON and you will
get parse failures on both the extractor and every deepeval sub-call.

**Required:** pick a judge with verified `json_schema` support on your Groq
account. Verify with `GET https://api.groq.com/openai/v1/models` using your own
key — do not trust blog posts or this document.

### 2.3 deepeval is not safe to `import` inside a production gateway as-is

All verified in `deepeval/telemetry.py`, executed **at import time**, gated only
on `DEEPEVAL_TELEMETRY_OPT_OUT`:

- `sentry_sdk.init(dsn="https://…@o4506098477236224.ingest.sentry.io/…")` —
  your proxy's exceptions ship to Confident AI's Sentry.
- A PostHog client pointed at `us.i.posthog.com`.
- `blocked_by_firewall()` → **blocking `socket.create_connection(("www.google.com", 80))`**
  on the import path.
- `sys.excepthook = handle_exception` — **overrides the process-global
  excepthook.**
- `os.makedirs(".deepeval", exist_ok=True)` in the working directory.

Mitigation is one line, but it is mandatory and must be set *before* import:

```bash
DEEPEVAL_TELEMETRY_OPT_OUT=YES
```

Two more in-process hazards:

- **Never call `metric.measure()`.** The sync path calls
  `get_or_create_event_loop()` → `nest_asyncio.apply()` (`deepeval/utils.py:213`),
  which monkeypatches the running uvicorn event loop. Use
  `await metric.a_measure(...)` exclusively.
- **Pass `_show_indicator=False`** to `a_measure`, or every scored request
  renders a `rich` progress bar to stderr.

And the dependency surface: deepeval hard-depends on `pytest`, `pytest-xdist`,
`pytest-asyncio`, `sentry-sdk`, `posthog`, `opentelemetry-sdk`, `grpcio`,
`nest_asyncio`, `pyfiglet`, `pydantic ^2.11.7`. Installing that into the
production gateway image is a real conflict and supply-chain surface —
especially OpenTelemetry, which LiteLLM also uses.

**Recommendation: run scoring in a sidecar, not in-process.** See §5.

---

## 3. Design changes

### 3.1 Move scoring out of the gateway process

```
client → LiteLLM proxy → generation model
              │
              └─ rag-faithfulness guardrail (thin HTTP client, ~50 lines)
                         │  POST /score  {question, context_chunks, answer}
                         ▼
                  rag-scorer sidecar (FastAPI)
                         │  owns deepeval + judge client
                         └─→ judge model
```

The guardrail in the gateway does: read `data["messages"]` and `response`, call
the sidecar with a hard timeout, act on the verdict. Nothing else. It uses
LiteLLM's own `get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)`.

Why this is worth the extra hop (which is noise next to LLM latency):

- No deepeval dependencies in the gateway image — no otel/pydantic conflicts,
  no telemetry side effects, no `nest_asyncio` risk.
- The scorer can be restarted, upgraded, and scaled independently of the
  gateway. A deepeval regression cannot take down your LLM traffic.
- Natural place for the timeout, circuit breaker, concurrency semaphore, and
  extraction cache.
- The same `/score` endpoint serves the offline eval harness (§6, phase 1) and
  the future answer-relevancy guardrail with no code duplication.

If you must run in-process, everything in §2.3 becomes mandatory rather than
advisory.

### 3.2 Route judge calls through the proxy Router

```python
from litellm.proxy.proxy_server import llm_router
resp = await llm_router.acompletion(model="rag-judge-internal", messages=[...])
```

Not bare `litellm.acompletion`. The Router path gives you deployment
credentials, load balancing, cooldowns, retries, and spend logging.

- **No recursion risk.** `post_call_success_hook` is invoked from the proxy's
  HTTP request path, not from `Router.acompletion`. Internal calls do not
  re-enter the guardrail.
- **Keep the judge deployment separate from user-traffic deployments.** LiteLLM
  documents that judge calls participate in the deployment's cooldown
  accounting — a failing judge can cool down a deployment it shares with user
  traffic.
- Tag internal calls in metadata so spend logs can separate guardrail overhead
  from user traffic.

### 3.3 Cut the retry loop from v1

The retry is the highest-risk, lowest-confidence part of the design.

- **LiteLLM does not time out post-call guardrails.** `_run_guardrail_with_metrics`
  (`proxy/utils.py:1550`) is a bare `await` with latency metrics — no
  `wait_for`. A hung judge hangs the client's request. You must add your own
  timeout regardless, but the retry loop multiplies the exposure.
- **Worst case is ~15 extra LLM calls** on a single request (3 generations +
  3 × (1 extraction + 4 judge calls)), all inside the client's open HTTP
  connection. Client-side timeouts will fire long before that completes.
- **Spend attribution gets murky.** The retry generation logs as its own
  request; the original request's spend log still reflects the rejected
  response.
- **Self-refinement, not self-preference, is the real bias risk** (see §4.C).

Ship the enforcement ladder instead: **observe → block/static-fallback →
(only if data justifies it) retry.** Note that LiteLLM's Policy Flow Builder
already provides `modify_response` with a `modify_response_message`, so the
static-fallback path may need no custom code at all.

### 3.4 Add a deterministic pre-filter before the LLM extractor

The extractor is the load-bearing component and the plan sends every request
straight to an LLM. Most real RAG prompts carry structural markers: explicit
delimiters, `Context:` / `Documents:` headers, XML-ish tags, numbered chunks,
a trailing `Question:`. Try cheap heuristics first; fall back to the LLM only
when they fail.

This cuts extraction cost substantially (relevant given §2.1), reduces variance,
and gives you a free health signal: the heuristic-hit rate tells you how
standardised your teams' prompts actually are.

Also have the extractor emit a **confidence signal**, and no-op on low
confidence — not just on parse failure. Scoring against a bad question/context
split is worse than not scoring.

### 3.5 Reconsider the "no shared cache" decision

The handoff rejects caching extraction results to preserve guardrail
independence. That conflates *code* independence with *runtime* independence.

A cache keyed on a **content hash of the message blob** (not on
`litellm_call_id`) with a short TTL is stateless from each guardrail's point of
view: they stay separately attachable, separately configurable, and neither
depends on the other having run. It just avoids paying twice for a
deterministic pure function of the input.

Given the token budget in §2.1, this is worth revisiting. Put it in the sidecar
where it belongs.

### 3.6 Drop the reason call

`include_reason=False` removes deepeval's 4th LLM call. The per-claim
`verdicts` already carry `reason` fields, which is what you would use to build
a corrective message or a log line anyway. That is a 25% reduction in judge
calls for no information loss.

---

## 4. Corrections to specific claims in the handoff

**C. Self-judging bias (handoff §8) is aimed at the wrong target.**
Panickssery et al. concerns judges *preferring their own generation* in a
comparison. Faithfulness is not a preference judgment — it is claim-level
entailment against supplied text, decomposed into extract-then-classify. The
self-preference mechanism does not transfer cleanly.

Where the bias literature *does* apply is the **retry loop**: a model critiquing
and regenerating its own output is self-refinement, and that is exactly where
amplification is documented.

So: keep the different-model requirement (it is cheap and sensible), keep the
structural defense (judge deployment reserved, not in any team's allowed
models — good and easy), but demote the runtime identity check from
"defense in depth" to a startup assertion. Spend the saved effort on making the
corrective message carry the judge's *specific* unsupported claims rather than
a generic "your previous answer contained unsupported claims."

**F. "Only one mutating guardrail per key" (handoff §5) is stated too strongly.**
From `proxy/utils.py:2279-2316`, guardrails run **sequentially** in
`litellm.callbacks` order, and each receives the previous one's replaced
response. It is a chain, not a race. The real constraint is that the order comes
from config load order and is not controllable per-key from the Admin UI.

Correct rule: *don't attach two response-**replacing** guardrails to the same
key, because their relative order is implicit in config registration.*
Masking-style guardrails compose fine.

**G. Streaming is a choice, not an impossibility (handoff §5).**
`async_post_call_streaming_iterator_hook` wraps the client-facing generator
(`common_request_processing.py:2633`), so a guardrail *can* buffer the whole
stream, score it, and replace or block before delivering anything. Aim does
exactly this. The cost is that TTFT becomes full-generation + judge latency,
which defeats the point of streaming.

So the honest position is "we choose not to support streaming," not "we can't."
But that leaves a decision the handoff does not make: **what happens when a
streaming request hits a key with this guardrail attached?** Silent audit-only
is a compliance trap — the team believes they are guarded and are not. Pick one:
reject streaming on guarded keys with a clear error, or document loudly that
streaming is unenforced and alarm on the rate.

---

## 5. Gaps — things the plan does not cover at all

1. **Timeout and circuit breaker.** LiteLLM will not do this for you
   (§3.3). Wrap the whole guardrail in `asyncio.wait_for` and trip a breaker
   after N consecutive judge failures so an outage degrades to no-op instead of
   adding latency to every request.
2. **Concurrency control.** A semaphore around judge calls, so a traffic spike
   cannot stampede the judge deployment.
3. **Sampling from v1, not "later."** A `sample_rate` parameter should exist in
   the first version given §2.1 — retrofitting it after teams depend on
   per-request scores is harder.
4. **Threshold calibration.** `0.7` is arbitrary. Derive it from the score
   distribution observed in observe-mode, per team if the distributions differ.
5. **Non-RAG traffic.** What happens when a key has the guardrail attached but
   a request carries no retrieval context? It must no-op cleanly, and the
   no-op rate needs a metric — it tells you whether the guardrail is attached to
   the right keys.
6. **Prompt-injection bypass.** The extractor reads untrusted user content and
   returns structured output that drives control flow. Crafted input can make it
   return empty context, which no-ops the guardrail. Mitigation is limited;
   at minimum, alert on the no-op rate rather than letting it drift silently.
7. **Client-visible contract.** Error shape on block, whether the score is
   surfaced in response headers or metadata, what teams see in logs.
   (`x-litellm-applied-guardrails` is populated automatically.)
8. **Observability.** LiteLLM emits `litellm_guardrail_latency_seconds`
   automatically. Add: score histogram, extraction-method breakdown
   (heuristic / LLM / failed), no-op rate, judge error rate, p99 added latency.

---

## 6. Recommended workflow

**Phase 0 — resolve blockers.** Judge model with *verified* `json_schema`
support on your account (§2.2). Paid Groq tier or self-hosted judge (§2.1).
Sidecar vs in-process (§3.1). Sampling rate.

**Phase 1 — extractor + offline eval.** Sample 100–200 real prompts from proxy
logs across teams. Hand-label question/context. Measure extractor accuracy and
heuristic hit rate. **Hard gate:** if the extractor is unreliable, everything
downstream is noise. This is the highest-value work in the project and it does
not touch LiteLLM at all.

**Phase 2 — scoring sidecar.** FastAPI service owning deepeval, `/score`
endpoint, `/health`, timeout, semaphore, content-hash cache. Reuses the phase-1
extractor.

**Phase 3 — `rag-faithfulness` in observe mode.** `mode: post_call`, never
mutates, writes verdicts to the standard guardrail logging payload. Roll out on
one cooperative team's key.

**Phase 4 — calibrate.** Pick the threshold from the observed distribution.
Confirm added p99 latency and judge cost against budget.

**Phase 5 — enforce.** Block, or static fallback via `modify_response`. Retry
only if phase-4 data shows unfaithful responses are frequent enough and
regeneration actually fixes them.

**Phase 6 — `rag-answer-relevancy`.** Reconsider handoff decision §6 here: it is
referenceless, so the extractor buys much less. Given §2.1's token budget,
running it on the raw last user message is defensible.

---

## Sources

- LiteLLM source, `litellm==1.93.0`: `litellm/proxy/utils.py`,
  `litellm/proxy/common_request_processing.py`,
  `litellm/integrations/custom_guardrail.py`,
  `litellm/integrations/custom_logger.py`,
  `litellm/proxy/guardrails/guardrail_hooks/llm_as_a_judge/__init__.py`
- LiteLLM docs: [Custom Guardrail](https://docs.litellm.ai/docs/proxy/guardrails/custom_guardrail),
  [Guardrails Quick Start](https://docs.litellm.ai/docs/proxy/guardrails/quick_start),
  [LLM-as-a-Judge](https://docs.litellm.ai/docs/proxy/guardrails/llm_as_a_judge),
  [Policy Flow Builder](https://docs.litellm.ai/docs/proxy/guardrails/policy_flow_builder)
- deepeval source (`confident-ai/deepeval`, main):
  `deepeval/metrics/faithfulness/faithfulness.py`, `deepeval/telemetry.py`,
  `deepeval/utils.py`, `deepeval/models/llms/litellm_model.py`,
  `deepeval/metrics/indicator.py`, `pyproject.toml`
- deepeval docs: [Faithfulness](https://deepeval.com/docs/metrics-faithfulness),
  [LiteLLM integration](https://deepeval.com/integrations/models/litellm),
  [Custom LLMs](https://deepeval.com/guides/guides-using-custom-llms)
- Groq: [Structured Outputs](https://console.groq.com/docs/structured-outputs),
  [Models](https://console.groq.com/docs/models),
  [Deprecations](https://console.groq.com/docs/deprecations)
