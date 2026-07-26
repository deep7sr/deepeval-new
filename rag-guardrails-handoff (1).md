# RAG guardrails on LiteLLM — project handoff

Continuing from a design conversation with Claude (chat). This document is the
full context so far. Treat it as the conversation history — pick up from
"Immediate next task" at the bottom.

## Environment

- LiteLLM proxy, self-hosted on the company's VM (not LiteLLM Cloud).
- LiteLLM **Enterprise** — used for its team/key-based guardrail attachment
  (guardrails are registered once in config, then infra attaches specific
  `guardrail_name`s to specific virtual keys/teams via the Admin UI, or via
  tag-based policy attachments).
- Model provider: **Groq free API**, used for BOTH the generation model and
  the judge model. This is new since the last design pass and needs explicit
  handling — see "Open decisions" below, this changes a load-bearing
  assumption from earlier in the design.
- Eval framework: **deepeval** (Confident AI's open-source LLM eval library).
- Judge model target: Gemma 4 (Google's open-weight family, released
  April 2026) — planned for production use via Groq.

## Goal

Build RAG-quality guardrails that run inside LiteLLM's guardrail hook system,
scoring live traffic with deepeval metrics, without requiring any app team to
change how they format their prompts (no enforced contract on where RAG
context lives in the request).

Two guardrails, to be built independently:
1. **`rag-faithfulness`** — checks whether the response is grounded in the
   retrieved context. **Build this one first** (current focus).
2. **`rag-answer-relevancy`** — checks whether the response addresses the
   question. Deferred until faithfulness is working.

## Why this is hard: no contract on where context lives

The RAG context (retrieved chunks) could be in the `system` message, the
`user` message, or split across both — there's no enforced convention across
teams, and we deliberately do not want to force one (no contract on client
teams). This means the guardrail can't just read `data["messages"]` and know
which part is "the question" vs "the context."

**Resolution reached:** use an LLM (Gemma 4, via Groq) as an extraction step.
Given the raw request, it segments it into `{"question": "...",
"context_chunks": [...]}`. This runs inside each guardrail, not as a separate
shared service.

## Key architecture decisions (in order reached)

1. **DeepEval faithfulness needs `input`, `actual_output`, `retrieval_context`.**
   None of these exist as explicit fields in an OpenAI-style chat completion
   request — they all have to be derived/extracted.

2. **LLM-based extraction, not raw-blob-as-context.** Feeding the whole raw
   prompt as `retrieval_context` distorts contextual-relevancy-style metrics
   (instructions get misjudged as irrelevant retrieved content). Faithfulness
   tolerates raw-blob context better than contextual relevancy does, but
   we're using clean extraction for both metrics anyway, for consistency —
   see point 6.

3. **Guardrails must be separately attachable**, matching how LiteLLM
   Enterprise's UI works (infra attaches `guardrail_name`s to teams/keys
   individually or via tag-based policies). Each guardrail is its own
   registered entry in `config.yaml`, even if they share code via a common
   Python module.

4. **Guardrails must be independent — no shared runtime state.** Each
   guardrail calls its own extraction, does its own metric scoring. No shared
   cache keyed by request id (an earlier design considered this for cost
   optimization, but was dropped in favor of true independence — see decision
   log below for why).

5. **Faithfulness needs `async_post_call_success_hook`, not pre_call.**
   `actual_output` doesn't exist until after generation, so this can't be a
   blocking pre-call guardrail. This also means:
   - **Only works for non-streaming responses.** Post-call guardrails on
     streaming responses only see the full assembled response after it's
     already been sent to the client — can't block/replace it. No streaming
     support planned for retry/fallback behavior.
   - Faithfulness **mutates the response** (retry, then fallback), so it's
     the only guardrail on a given key allowed to do this. Don't attach a
     second response-mutating guardrail alongside it on the same key —
     execution order between two mutating guardrails isn't reliable, and
     they'd fight over which one's rewrite "wins."

6. **Decision: use extraction for both metrics, even though answer-relevancy
   could technically skip it.** Answer relevancy is referenceless (only
   needs `input` + `actual_output`) and, in principle, degrades gracefully if
   you just feed it the raw last user message as `input` — the judge model
   can usually locate the real question inside a jumbled blob well enough,
   since it's judging "is the response on-topic," not doing exact matching.
   Decided to use the extractor for both anyway, prioritizing consistency and
   accuracy over the (real, accepted) added cost. If cost pressure shows up
   later, this is the first place to trim.

7. **Faithfulness retry design:**
   - Score → if grounded (score ≥ threshold), return response as-is.
   - If not grounded: regenerate by calling the **same generation model**
     again, appending a corrective message that includes the judge's stated
     reason ("your previous answer contained claims not supported by
     context... regenerate using only the context above").
   - Repeat up to `max_retries` (agreed default: 2).
   - If still failing after retries exhausted: replace the response with a
     static fallback message, log the outcome.
   - Each retry costs one full generation call + one full judge call —
     worst case ~3x latency on a failing request. Accepted tradeoff.

8. **Self-judging bias — must be structurally prevented, not just avoided by
   convention.** Research (Panickssery et al., and follow-up work on
   self-preference bias / self-refinement bias amplification) shows LLM
   judges systematically favor their own generations, and using a model to
   critique-then-refine its own output can amplify this rather than correct
   it. Two layers of defense agreed on:
   - **Structural (primary):** the judge model deployment must never be
     exposed to any team as a generation target. In LiteLLM config, give it
     its own reserved `model_name` and don't include it in any team's allowed
     models.
   - **Runtime check (defense in depth):** guardrail code compares the
     request's generation model against the judge model's identity before
     scoring; if they match, either skip or route to a different judge.
   - **THIS IS NOW URGENT TO RESOLVE** — see "Open decisions" below, since
     both generation and judge are planned to run on the same Groq API.

9. **Extraction failure handling:** the extractor never raises. On any
   parsing failure it degrades to "no context found" (empty
   `context_chunks`, falls back to last user message as the question) rather
   than guessing — this means context-dependent guardrails simply no-op on
   extraction failure rather than scoring against garbage. Worth logging how
   often this happens as a health signal.

## Decision log: things considered and reconsidered

- **Shared extraction cache (rejected in favor of independence):** an earlier
  pass considered caching extraction results per `litellm_call_id` so that
  if a team attached both faithfulness and contextual-relevancy, extraction
  only ran once and both guardrails read from cache. This was reconsidered —
  the requirement is that guardrails be fully independent (each with its own
  extractor, metric calc, and — for faithfulness — retry logic), no shared
  runtime state. Cost of duplicated extraction calls is the accepted
  tradeoff for that independence.
- **Combining extraction + deepeval's internal multi-step scoring into one
  LLM call (considered, not adopted):** deepeval's metrics internally
  decompose into multiple LLM calls (e.g. faithfulness extracts claims, then
  classifies each one) rather than one holistic score — this is deliberate
  scaffolding to make LLM-as-judge scoring more reliable, especially
  important when using a smaller/weaker judge model like Gemma 4. Collapsing
  this into a single-shot prompt would reduce call count but remove that
  reliability scaffolding right when it matters most (weaker judge). Decided
  against collapsing it; if cost is still an issue, sample traffic instead
  (score a percentage of requests) rather than compress the metric's
  internal steps.
- **Model considered for judge: Gemma 4** (open-weight, Google, released
  April 2026, sizes E2B/E4B/12B/26B-A4B/31B, native system-role support,
  configurable reasoning mode). Flagged risks: weaker instruction-following
  than frontier judge models, needs constrained/structured decoding (JSON
  schema enforcement) to avoid malformed extraction output, needs few-shot
  examples in the extraction prompt, and needs its own offline evaluation
  (check extraction accuracy against a labeled sample) before trusting it in
  production.

## Reference code drafted earlier (illustrative, not final)

Earlier in the conversation, before this "let's actually build it" phase,
draft code was written for:
- `extractor.py` — shared extraction function (`extract_question_and_context`)
- `faithfulness_guardrail.py` — `RagFaithfulnessGuardrail(CustomGuardrail)`
  with retry loop and fallback
- `answer_relevancy_guardrail.py` — `RagAnswerRelevancyGuardrail(CustomGuardrail)`,
  observe-only
- `config.yaml` — registers both guardrails + a reserved
  `gemma4-judge-internal` model deployment

These were premature (written before the architecture discussion was
finalized) and assumed a dedicated Gemma 4 deployment, not Groq. They're a
useful reference for shape/structure but need to be reworked for:
- Groq as the actual provider for both generation and judge models
- The now-open question of how to keep generation and judge model identities
  distinct on Groq (see below)
- Whatever Groq-specific quirks exist around `response_format` /
  structured JSON output, since the extractor depends on reliable JSON output
  from the judge model

## Open decisions to resolve in the new session (start here)

1. **Groq model selection for generation vs. judge — must be different
   models/deployments**, not just different config entries pointing at the
   same underlying model, to preserve the self-judging defense. Need to pick:
   - Which Groq-hosted model serves as the generation model for RAG teams.
   - Which Groq-hosted model serves as the judge (ideally Gemma 4, if/when
     available on Groq — needs verification of current Groq model catalog,
     since this project treats "Gemma 4 on Groq" as a planned/production
     target, not yet confirmed available).
2. **Groq free tier rate limits** — faithfulness with retries multiplies
   calls (extraction + score, up to 3x on retries). Need to check whether
   Groq's free tier rate limits are workable for this, or whether sampling
   traffic is required from day one rather than as a later optimization.
3. **deepeval + Groq integration** — deepeval's metrics default to OpenAI
   judge models. Using Groq as the judge requires wrapping it via deepeval's
   custom model interface (`DeepEvalBaseLLM`) or routing deepeval's calls
   through the LiteLLM proxy itself. Needs to be worked out concretely.
4. **`response_format: {"type": "json_object"}` support on Groq** — the
   extractor's reliability depends on structured JSON output from the judge
   model. Need to confirm Groq's API supports this for whichever model is
   chosen, or use a different structured-output approach (e.g. explicit
   grammar/schema constraint if Groq supports it, or robust manual JSON
   parsing with retries).

## Immediate next task

Build the **`rag-faithfulness`** guardrail end-to-end, adapted for:
- LiteLLM self-hosted on the company VM
- Groq free API as both generation and judge provider (with the distinct-model
  requirement above resolved first)
- Real, runnable code — not the illustrative draft from earlier — including
  the `config.yaml` wiring, tested against an actual Groq-backed LiteLLM
  deployment if possible.

Answer relevancy comes after faithfulness is working end-to-end.
