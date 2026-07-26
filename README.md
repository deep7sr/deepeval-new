# DeepEval faithfulness guardrail for LiteLLM

A LiteLLM proxy guardrail that grades every RAG answer against its retrieval
context using DeepEval's `FaithfulnessMetric`, and — when the answer isn't
grounded — sends it back to the frontier model with the grader's specific
objection attached. After a configurable number of attempts it falls back to a
safe message.

The judge is an open-source model on your own hardware, so the check costs
GPU-seconds rather than frontier-model tokens.

```
client ──▶ LiteLLM proxy ──▶ Claude / GPT ──┐
                                            │  ModelResponse
                            ┌───────────────▼──────────────────┐
                            │ async_post_call_success_hook     │
                            │  1. recover retrieval_context    │
                            │  2. FaithfulnessMetric ──▶ judge │──▶ vLLM (Qwen 7B)
                            │  3. score >= threshold? ─── yes ─┼──▶ answer goes out
                            │  4. no ─▶ corrective re-prompt ──┼──▶ back to step 1
                            │  5. retries spent ──▶ fallback   │
                            └───────────────┬──────────────────┘
                                            ▼
                                         client
```

---

## Why the post-call hook can do this at all

Most guardrail hooks can only accept or reject. This one rewrites, and that
rests on one specific detail of LiteLLM's implementation — in
`litellm/proxy/utils.py`, `ProxyLogging.post_call_success_hook`:

```python
guardrail_response = await callback.async_post_call_success_hook(
    user_api_key_dict=user_api_key_dict, data=data, response=response,
)
if guardrail_response is not None:
    response = guardrail_response      # <-- the hook's return value wins
```

It runs after the model responds and **before** the body is serialised to the
client, and whatever it returns replaces the response. So the hook can call the
model again itself and hand back the better answer. Returning `None` means
"leave it alone".

The four hooks available on a `CustomGuardrail`, and why this one is `post_call`:

| Hook | Mode | Runs | Can it help here? |
|---|---|---|---|
| `async_pre_call_hook` | `pre_call` | before the model, blocking | No — there's no answer yet |
| `async_moderation_hook` | `during_call` | parallel to the model | No — input only, can't modify |
| `async_post_call_success_hook` | `post_call` | after the model, before the client | **Yes** — and its return value replaces the response |
| `async_post_call_streaming_iterator_hook` | `post_call` | per chunk | Only if you buffer; see below |

---

## Streaming: read this before you promise it to anyone

**For streaming requests, LiteLLM's post-call guardrails are audit-only.** They
run from `_run_deferred_stream_guardrails`, after the full streaming pipeline
has completed. LiteLLM's own source says so:

> This is audit-only — content has already been delivered to the client.

Which means a retry loop on a streaming route cannot un-send a hallucination.
You have three options:

1. **Don't stream the guarded routes.** Simplest, and honest about the latency
   you're already paying: a faithfulness check plus up to two regenerations is
   not a low-latency operation regardless of transport.
2. **`buffer_streaming: true`.** This guardrail's
   `async_post_call_streaming_iterator_hook` then holds every chunk, assembles
   them with `stream_chunk_builder`, runs the full check-and-retry loop, and
   only then emits. The client still gets SSE, so nothing on their side
   changes — but time-to-first-token becomes time-to-last-token plus the
   guardrail. It is streaming in shape only.
3. **Accept audit-only on streaming routes**, and use the scores for alerting
   rather than enforcement.

The guardrail refuses to double-charge you: with `buffer_streaming: true`, the
non-streaming hook no-ops on streaming requests so the deferred audit pass
doesn't re-run the judge.

---

## The hard part: where does `retrieval_context` come from?

`FaithfulnessMetric` needs three fields — `input`, `actual_output`, and
`retrieval_context`. Your application has all three. **The proxy does not.** By
the time a request reaches LiteLLM the retrieved documents have been flattened
into a prompt string, and nothing marks which bytes were retrieved.

This is the single biggest design decision in the whole setup, so the guardrail
supports two routes and prefers the first:

### 1. Explicit — recommended

The application passes the documents in the request body. One-line change on the
client, exact on the proxy side, no parsing to get wrong:

```python
client.chat.completions.create(
    model="gpt-4o",
    messages=[...],
    extra_body={
        "metadata": {
            "retrieval_context": [doc.page_content for doc in retrieved_docs],
            "guardrails": ["deepeval-faithfulness"],
        }
    },
)
```

Accepted at `metadata.*`, `litellm_metadata.*`, `metadata.guardrail_config.*`,
or the top level of the body. Keys are configurable via
`context_metadata_keys`; each accepts a string, a list of strings, or a list of
`{"text": ...}` / `{"content": ...}` dicts.

### 2. Tag extraction — zero application changes

If your prompt template wraps retrieved documents in delimiters, the guardrail
pulls them back out:

```
<context>Acme reported revenue of 12.4M USD in Q3 2025.</context>
<document_2>Headcount was 340.</document_2>
```

Numbered variants (`<document_1>`, `<doc-2>`) are handled. Only `system`, `user`
and `developer` turns are scanned — deliberately: if an assistant turn could
contribute context, a previous hallucinated answer would become the ground
truth its successor is graded against.

### 3. Neither → the guardrail no-ops

A request with no discoverable context isn't a RAG request, and there's nothing
for it to be faithful *to*. Set `require_context: true` if you'd rather treat a
missing context as a failure on routes where it should always be present.

---

## Cost and latency — the part worth deciding before you build

`FaithfulnessMetric.a_measure` is **not one LLM call.** Per evaluation it runs:

1. truths extraction from the context, and claims extraction from the answer,
   concurrently
2. a verdict call, one verdict per claim
3. a reason call, if `include_reason` is on

So ~4 judge calls per evaluation. With `max_retries: 2` a fully worst-case
request is:

| | frontier calls | judge calls |
|---|---|---|
| grounded first try | 1 | ~4 |
| grounded on retry 1 | 2 | ~8 |
| exhausted after 2 retries | 3 | ~12 |

Latency is additive, not parallel. Budget for a p99 of several seconds on top of
the model's own time. That is the real cost of this architecture, and it's why
the guardrail ships with several cost controls on by default:

- `default_on: false` — opt in per request; a faithfulness check on a non-RAG
  request is pure latency
- `min_output_chars: 40` — "I don't know." doesn't need a judge
- `skip_tool_calls: true` — a tool call has no prose to ground
- `max_output_chars: 20000` — caps the pathological case
- `include_reason: false` saves one call per evaluation, but the reason text is
  what the corrective re-prompt is built from, so retries get noticeably worse.
  Worth it only if `max_retries: 0`.

---

## Choosing and running the judge

The judge is reached over a plain OpenAI-compatible HTTP endpoint —
`OpenAICompatibleJudge` in `deepeval_guardrail/judge.py`. vLLM, SGLang, TGI,
llama.cpp's server, LM Studio and Ollama's `/v1` shim all work.

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct \
  --port 8000 --max-model-len 16384
```

**Structured output is the thing that makes or breaks a small judge.** DeepEval
asks for JSON matching a Pydantic schema at every step. Servers implementing
OpenAI's `response_format: {"type": "json_schema"}` (vLLM ≥ 0.6, SGLang, TGI)
constrain decoding to the schema, which is what makes a 7B model reliable here.
Set `judge_supports_json_schema: true` for those. Ollama and other
`json_object`-only servers need `false`, which falls back to putting the schema
in the prompt and leaning on DeepEval's lenient parser — expect more retries and
some `guardrail_failed_to_respond`.

DeepEval's docs are upfront that the default metric prompts are tuned for
OpenAI-class models. Before trusting a smaller judge in production, run:

```bash
JUDGE_API_BASE=http://localhost:8000/v1 \
JUDGE_MODEL=Qwen/Qwen2.5-7B-Instruct \
python scripts/smoke_test.py
```

It checks a grounded answer, a fabricated figure, and an unsupported inference.
A judge that can't separate those three isn't ready to gate traffic. In that
case: step up to a 14B/32B judge, or customise the metric's
`evaluation_template`.

### Why not `deepeval.models.LiteLLMModel`?

It exists, and it works, but it dispatches through the `litellm` Python package
in-process. From inside a proxy guardrail that means either re-entering your own
proxy over HTTP — where every `default_on` guardrail fires on the judge call
itself — or maintaining a second copy of your routing config. A direct
`AsyncOpenAI` client to the judge keeps it on a separate path with its own
timeout and its own concurrency budget (`judge_max_concurrency`, which matters:
one evaluation fans out into several calls, and a traffic burst will otherwise
open hundreds of sockets against a single vLLM replica).

If you want judge spend in LiteLLM's spend logs anyway, point `judge_api_base`
at the proxy and add the judge model to `model_list` — but make sure this
guardrail never runs on the judge model, or it will grade its own grading.

### Note on the `deepeval` callback already in LiteLLM

LiteLLM ships `litellm/integrations/deepeval/` — that's the Confident AI
**tracing** integration, which ships traces to their platform. It is unrelated to
running metrics as a guardrail. Nothing here talks to Confident AI;
`DEEPEVAL_TELEMETRY_OPT_OUT` is set at import time in `evaluator.py`.

---

## Setup

```bash
pip install -e .                # makes deepeval_guardrail importable
pip install "litellm[proxy]"
cp .env.example .env            # fill in keys + JUDGE_API_BASE
litellm --config config/litellm_config.yaml
```

Then send a request that opts in:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [
      {"role": "system", "content": "Answer only from the sources.\n<context>Acme reported revenue of 12.4M USD in Q3 2025.</context>"},
      {"role": "user", "content": "How did Acme do in Q3?"}
    ],
    "metadata": {"guardrails": ["deepeval-faithfulness"]}
  }'
```

### The config gotcha that will cost you an afternoon

LiteLLM resolves `guardrail: a.b.ClassName` as a **file path relative to the
config file's directory** (`get_instance_fn` in
`litellm/proxy/types_utils/utils.py`), loaded via `spec_from_file_location`. It
is not a normal Python import and there is no fallback to one. A package with
relative imports, referenced directly, will fail at startup.

Hence `config/litellm_guardrail.py`: a shim sitting next to the config that
imports the real class from the installed package. That's what
`guardrail: litellm_guardrail.DeepEvalFaithfulnessGuardrail` points at. If you
move the config, move the shim with it.

---

## Configuration

Every key goes under the guardrail's `litellm_params` in `config.yaml`
(LiteLLM's `LitellmParams` is declared `extra="allow"`, so unknown keys are
forwarded to the guardrail's `__init__`). Each also has a
`DEEPEVAL_GUARDRAIL_<FIELD>` environment variable; config.yaml wins.

| Key | Default | Notes |
|---|---|---|
| `judge_model` | `qwen2.5-7b-instruct` | as your judge server names it |
| `judge_api_base` | `http://localhost:8000/v1` | OpenAI-compatible endpoint |
| `judge_timeout` | `20.0` | per judge call |
| `judge_max_concurrency` | `8` | in-flight judge calls across all requests |
| `judge_supports_json_schema` | `true` | `false` for Ollama and json_object-only servers |
| `threshold` | `0.7` | fraction of claims that must be supported |
| `include_reason` | `true` | +1 judge call; powers the corrective re-prompt |
| `evaluation_timeout` | `45.0` | budget for one whole evaluation |
| `max_retries` | `2` | regeneration attempts after the first failure |
| `retry_temperature` | `0.2` | slightly above 0 so the retry actually differs |
| `on_exhausted` | `fallback` | `fallback` \| `block` (HTTP 400) \| `pass` |
| `on_error` | `open` | judge down: `open` = ship it, `closed` = treat as failure |
| `fallback_message` | see config | also honours LiteLLM's `violation_message_template` |
| `context_metadata_keys` | `[retrieval_context, context, documents]` | |
| `context_tags` | `[context, document, doc]` | |
| `require_context` | `false` | `true` = missing context is a failure |
| `min_output_chars` | `40` | skip trivially short answers |
| `max_output_chars` | `20000` | `0` disables |
| `skip_tool_calls` | `true` | |
| `buffer_streaming` | `false` | see the streaming section |
| `annotate_response` | `true` | scores into `_hidden_params` |

### Picking `on_error`

This is a policy question, not a technical one. `open` means a judge outage
degrades to today's behaviour — ungrounded answers get through, but the product
keeps working. `closed` means a judge outage turns into fallback messages for
every RAG request. For a hallucination guardrail specifically, `open` plus an
alert on `guardrail_failed_to_respond` is usually the right trade; a judge that
is down is a very different event from an answer that is wrong. Start there,
tighten if your risk profile demands it.

---

## What the corrective re-prompt looks like

Not "try again" — the rejected answer is appended as a real assistant turn, then
a user turn carries the grader's specific findings:

```
[original system + user messages]
assistant: Acme reported revenue of 25M USD in Q3 2025...
user: Your previous answer was checked against the source material and was
      found to contain statements that the sources do not support.

      Specifically, these statements are not grounded:
      - Acme reported revenue of 25M USD — the source states 12.4M USD

      Rewrite your answer so that every single statement in it is directly
      supported by the source material above.
      - Do not add facts, numbers, dates, names or causal claims...
      - If the sources genuinely do not contain the answer, say so plainly...
      - Answer the user's original question directly. Do not mention this
        correction, the review process, or your previous attempt.
```

Keeping the rejected answer in the transcript makes this a revision task rather
than a fresh generation, which in practice preserves the parts that *were*
grounded.

The retry goes through the proxy's `llm_router`, so aliases, deployment
selection and fallbacks behave as usual — and router calls don't re-enter
`post_call_success_hook`, so there's no recursion risk. The original request's
`metadata` is forwarded so retry spend is attributed to the same key and team,
tagged `deepeval_faithfulness_retry: true`.

---

## Observability

Each verdict is recorded through LiteLLM's standard guardrail logging
(`add_standard_logging_guardrail_information_to_request_data`), so it flows to
whatever callbacks you've configured — Langfuse, Datadog, OTEL, spend logs —
with `guardrail_status` set to:

- `success` — passed (possibly after retries)
- `guardrail_intervened` — fallback substituted or request blocked
- `guardrail_failed_to_respond` — judge errored, or exhausted under `on_exhausted: pass`
- `not_run` — skipped (no context, too short, tool call)

The payload carries per-attempt scores, reasons and judge latency. With
`annotate_response: true` the summary is also on the response's
`_hidden_params["deepeval_faithfulness"]`.

Worth alerting on: the rate of `guardrail_failed_to_respond` (judge health), and
the ratio of `regenerations > 0` (how often your RAG pipeline is producing
ungrounded answers in the first place — arguably the more actionable number,
since a guardrail firing constantly is a retrieval problem wearing a
generation-problem costume).

---

## Layout

```
deepeval_guardrail/
  guardrail.py     the CustomGuardrail: hooks, retry loop, policy
  evaluator.py     FaithfulnessMetric wrapper (fresh metric per call — see below)
  judge.py         OpenAICompatibleJudge (DeepEvalBaseLLM over any OpenAI endpoint)
  context.py       recovering retrieval_context from a proxy request
  regeneration.py  corrective re-prompt construction + the model re-call
  settings.py      config.yaml / env / defaults
config/
  litellm_config.yaml
  litellm_guardrail.py   the loader shim
scripts/smoke_test.py    judge sanity check, no proxy needed
tests/                   36 tests, no network
```

### One trap worth calling out

`FaithfulnessMetric` is **stateful** — `score`, `reason`, `truths`, `claims` and
`verdicts` are instance attributes written during `a_measure`. Sharing a single
metric instance across concurrent proxy requests interleaves those writes and
hands request A's reason to request B. `evaluator.py` therefore builds a fresh
metric per evaluation; only the judge (an HTTP client) is shared.
`tests/test_evaluator.py::test_metric_state_is_not_shared_between_concurrent_evaluations`
guards it.

## Tests

```bash
pip install -e ".[test]"
pytest
```

36 tests, no network access required. Verified against both `deepeval` 2.9.3 and
4.1.3 — `a_measure`'s private kwargs changed between those, so `evaluator.py`
inspects the signature rather than pinning a version.
