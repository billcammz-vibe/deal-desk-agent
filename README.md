# Deal Desk Agent

[![tests](https://github.com/billcammz-vibe/deal-desk-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/billcammz-vibe/deal-desk-agent/actions/workflows/ci.yml)

A multi-agent contract deal-desk: an **orchestrator** agent calls real tools in a loop
it controls itself — extract clauses, check them against a playbook, assess risk,
draft redlines, assemble a brief — and a separate **critic** agent reviews the result
against the original contract before it's final. Comes with a 16-contract synthetic
**eval harness** that scores the whole thing end to end.

```
python -m deal_desk run eval/gold/contract_01.txt --auto-approve
```

## Why this exists

Most "AI contract review" demos are a single structured-output call: paste a contract
in, get JSON out. That's a legitimate pattern (see [Design notes](#design-notes)), but
it isn't agentic, and it has no independent check on its own output. This project is
built around two things that pattern doesn't have:

1. **A real tool-use loop.** The orchestrator decides which of 5 tools to call, in
   what order, and how to batch them — nothing here hardcodes
   `extract → assess → draft → finalize`. When `finalize_brief` is missing something,
   it returns a specific error and the *model* decides what to call next to fix it.
2. **A critic that can send work back.** A second agent, with its own system prompt
   and no visibility into *how* the draft was produced, reviews it against the
   playbook and the source contract and can request exactly one revision pass.

## Quickstart

Requires Python 3.11+.

```bash
git clone https://github.com/billcammz-vibe/deal-desk-agent.git
cd deal-desk-agent
python -m venv .venv && source .venv/bin/activate   # or: uv venv && source .venv/bin/activate
pip install -r requirements-dev.txt                  # or: uv pip install -r requirements-dev.txt

cp .env.example .env    # then edit .env and set ANTHROPIC_API_KEY

# Analyze a contract from the CLI
python -m deal_desk run eval/gold/contract_01.txt --auto-approve

# Or the Streamlit UI (upload/paste, watch the agents live)
streamlit run streamlit_app.py

# Run the eval harness (16 synthetic contracts, live API calls)
python -m eval.run_eval

# Unit tests (fast, no network, no API key needed)
pip install -r requirements-dev.txt
pytest
```

`--auto-approve` skips the interactive export confirmation (see
[Guardrails](#guardrails)); drop it to be prompted.

### Environment variables

| Variable | Required | Default | Notes |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | yes | — | [console.anthropic.com/settings/keys](https://console.anthropic.com/settings/keys) |
| `ANTHROPIC_MODEL` | no | `claude-haiku-5-5` | Orchestrator + critic model. Everything defaults to the cheapest tier; bump this to `claude-sonnet-5-5` or `claude-opus-5-5` for stronger reasoning at higher cost |
| `ANTHROPIC_TOOL_MODEL` | no | `claude-haiku-5-5` | Model behind the two LLM-backed tools (see below) |

## Architecture

```mermaid
flowchart TD
    U[Contract text] --> O

    subgraph Orchestrator loop
        O[Orchestrator agent<br/>reason → tool call → observe] -->|extract_clauses| T1[LLM sub-call: submit_clauses]
        O -->|lookup_playbook_rule| T2[Deterministic: playbook.yaml]
        O -->|assess_risk| T3[Deterministic: scoring.py]
        O -->|draft_redline| T4[LLM sub-call: submit_redline]
        O -->|finalize_brief| T5[Deterministic: assemble + pydantic-validate]
        T1 --> RS[(Shared RunState)]
        T2 --> RS
        T3 --> RS
        T4 --> RS
        T5 --> RS
        RS --> O
    end

    T5 -->|draft NegotiationBrief| C[Critic agent<br/>independent review]
    C -->|approve| G
    C -->|revise, one pass max| O
    G[Approval gate] -->|approved| X[Export brief.json]
    G -->|denied| STOP[Trace saved, nothing written]
```

| Module | Responsibility |
|---|---|
| `deal_desk/models.py` | Pydantic schemas — the single source of truth. `NegotiationBrief` enforces exactly one clause per category and a redline for every high/medium risk |
| `deal_desk/playbook.py` + `playbook.yaml` | The 9 standard positions, one YAML file, validated at load |
| `deal_desk/scoring.py` | **Deterministic** playbook matching + risk severity. No LLM call — this is the part the eval harness can score exactly |
| `deal_desk/tools.py` | The 5 tools the orchestrator can call; dispatch + error handling |
| `deal_desk/llm.py` | Anthropic client, retry/backoff, a forced-single-tool-call helper |
| `deal_desk/orchestrator.py` | The reason → tool-call → observe loop (`tool_choice: auto`, model picks everything) |
| `deal_desk/critic.py` | The second agent: independent review, one revision pass |
| `deal_desk/agent_run.py` | Wires orchestrator → critic → optional revision; shared by `pipeline.py` and the eval harness |
| `deal_desk/pipeline.py` | Adds the approval gate and the export step on top of `agent_run` |
| `deal_desk/run_state.py` | The shared memory tools read/write instead of round-tripping big payloads through the model |
| `deal_desk/trace.py` | Every step, tool call, and token count — printed live and saved to `traces/<id>.json` |
| `eval/` | Synthetic gold contracts, metrics, and the live eval driver |

### The 5 tools

| Tool | Backed by | Notes |
|---|---|---|
| `extract_clauses` | LLM (cheap model) | One forced tool-use call extracts all 8 clause types at once |
| `lookup_playbook_rule` | Deterministic | Reads `playbook.yaml`; batchable across clause types |
| `assess_risk` | **Deterministic** | Compares extracted clause fields against playbook thresholds — this is a rule engine, not a judgment call |
| `draft_redline` | LLM (cheap model) | Only called for clauses flagged high/medium severity |
| `finalize_brief` | Deterministic | Assembles + pydantic-validates. Returns a specific error (e.g. "never risk-assessed: governing_law") rather than failing silently — the orchestrator reads the error and calls the right tool again |

Splitting it this way was a deliberate call: clause extraction and redline drafting are
real natural-language tasks that need a model, but *scoring a clause against a numeric
threshold* doesn't, and making it deterministic is what lets the eval harness unit-test
"playbook matching" exactly, with no model variance (see `tests/test_scoring.py`).

### Why the critic and orchestrator don't share one prompt

This is the actual multi-agent part, so it's worth being specific about what's real
here: the critic is a **separate API call** with a **separate system prompt**, given
only the finished `NegotiationBrief` and the original contract text — not the
orchestrator's reasoning or tool-call trace. It genuinely re-derives whether the brief
is right; it isn't a second pass of the same context. If it says `revise`, its notes
go back into the orchestrator's message history as a new user turn, and the loop runs
again — capped at one extra round, per the brief.

## Guardrails

- **Approval gate.** `finalize_brief` only assembles and validates in memory; it writes
  nothing. The actual export (`briefs/<run_id>.json`) happens after an explicit
  approval callback — an interactive `y/N` prompt in the CLI, auto-approved in the eval
  harness and with `--auto-approve`, a button in Streamlit.
- **Retry with backoff.** `deal_desk/llm.py` retries transient Anthropic API errors
  (rate limits, connection errors) with exponential backoff.
- **Structured output, validated, with repair.** The two LLM-backed tools force a
  specific tool call via `tool_choice`, validate the result through the same pydantic
  schema used everywhere else, and get exactly one repair re-prompt (the validation
  error fed back to the model) before giving up.
- **Tool errors don't crash the loop.** Every tool call is wrapped; a bad call (wrong
  args, not-yet-extracted clause type, a validation failure) comes back as an
  `is_error` tool result the orchestrator can react to, not an exception that kills the
  run.

## Observability

Every step — which agent, which tool, the arguments, a result summary, and token
usage — is logged to a `Trace`, printed to the console as it happens, and saved whole
to `traces/<run_id>.json`. The Streamlit app renders the same trace live in the page.

## Eval harness

```bash
python -m eval.run_eval                              # all 16 contracts
python -m eval.run_eval --contracts contract_01       # quick smoke test
```

`eval/generate_eval_set.py` builds 16 fictional SaaS contracts from a fixed library of
clause-text variants (meets / deviates-in-a-specific-way / missing, per clause type).
The gold label for each clause **is** the structured data used to render its text, so
gold is correct by construction — there's no separate hand-labeling step that could
drift from the contract text. Variant assignment is a fixed per-clause-type offset, no
RNG: re-running the generator reproduces byte-identical contracts.

"Expected playbook verdict" is likewise *derived*, not hand-labeled a second time: the
harness runs the real `deal_desk.scoring.score_clause` — the same deterministic code
path the live system uses — against the gold clause data. That means playbook-verdict
accuracy is, honestly, mostly a proxy for extraction accuracy in this architecture,
since scoring itself has zero variance.

**Critic catch rate** is measured by seeded fault injection, not by hoping the model
makes a mistake on its own: for every contract where the finished brief has a
high-severity risk, the harness copies the brief, flips that risk's severity to `low`,
and sends the corrupted copy to a fresh critic call. "Caught" = the critic said
`revise`. This isolates the critic's judgment from whatever extraction noise the
orchestrator happened to produce on a given run.

### Scorecard

Run on `claude-sonnet-5-5` (orchestrator + critic) / `claude-haiku-5-5` (extraction +
redline drafting), 2026-12-07 on this repo's own API key, all 16 contracts, with
`--contracts` unset. That was this project's *original* default; the orchestrator
and critic now default to `claude-haiku-5-5` as well (see [Environment
variables](#environment-variables)) to keep a run cheap out of the box, so a fresh
`python -m eval.run_eval` with no overrides will use a cheaper model than the one
this table reports and should be expected to score somewhat lower, especially on
field accuracy. Set `ANTHROPIC_MODEL=claude-sonnet-5-5` to reproduce this table.

| Metric | Result |
|---|---|
| Clause extraction (found/not-found) precision / recall / F1 | 1.000 / 1.000 / 1.000 (tp=91 fp=0 fn=0 tn=37) |
| Structured field accuracy | 0.887 (134/151) |
| Playbook-verdict accuracy | 0.965 (139/144) |
| End-to-end task success rate | 0.688 (11/16) |
| Critic catch rate (seeded severity-flip fault) | 1.000 (14/14 eligible contracts) |
| Avg critic rounds per contract | 1.88 |
| Avg tool calls per contract | 7.69 |
| Avg tokens per contract | 45,667 in / 6,637 out |

Extraction found/not-found is perfect, and the critic caught every seeded fault, but
**end-to-end success is only 69%** — 5 of 16 contracts have at least one clause where a
structured field (not whether the clause was found, but e.g. the exact cap_months or
late-fee percentage) or a downstream playbook-verdict status didn't exactly match gold.
That gap between near-perfect found/not-found and 69% full-success is the real,
unflattering signal this harness exists to surface: getting the coarse answer right is
much easier than getting every detail right, and only the latter is what a lawyer could
actually rely on.

Raw per-contract results: `eval/results.json` (regenerated each run, gitignored).

## Limitations and known issues

- **No OCR.** PDF text extraction (`pypdf`) fails silently on scanned/image-only PDFs —
  you'll get an empty or near-empty contract and a brief that reports everything
  missing. There's no detection or warning for this yet.
- **8 clause types, not 11+.** Scoped down from a fuller playbook (e.g. no
  non-compete, no data-processing/DPA clause, no insurance requirements) to keep the
  deterministic scorer and the eval set tractable. Adding a clause type means adding a
  variant set in `eval/generate_eval_set.py`, a rule in `playbook.yaml`, fields on
  `Clause`, and a branch in `scoring.py`.
- **Flat optional fields on `Clause`, not a discriminated union.** The reference design
  this project deliberately contrasts with
  ([`contract-review`](https://github.com/billcammz-vibe/contract-review)) uses a typed
  discriminated union per clause category. Here, every clause-type-specific field
  (`cap_months`, `net_days`, ...) lives directly on `Clause` as `Optional`, which is
  simpler to express as one tool `input_schema` but gives up some type safety — nothing
  stops a `payment_terms` clause from technically having a `cap_months` value (it'll
  just be ignored by `scoring.py`, which only reads the fields relevant to its own
  clause_type).
- **Playbook-verdict accuracy is bottlenecked by extraction, by design.** See the eval
  section above — this is not a bug, but it does mean the eval harness mostly measures
  one thing twice from two angles. A genuinely independent check would need a second,
  differently-sourced gold label for risk severity.
- **Critic catch rate only tests one fault type.** The seeded fault is always
  "under-report a real high-severity risk as low." It says nothing about whether the
  critic would catch a fabricated risk, a wrong clause-type attribution, or a redline
  that doesn't actually fix the gap it claims to.
- **No conversation-level cost cap.** `MAX_ITERATIONS = 20` bounds the orchestrator
  loop, but nothing stops a pathological contract (or a model having a bad day) from
  burning most of that budget on a single run. There's no dollar-cost ceiling.
- **Single-run critic, not adversarial.** The critic gets one shot per orchestrator
  pass; it doesn't get to see *why* the orchestrator made a choice, which limits how
  specific its revision notes can be on genuinely ambiguous language.

## Design notes

Why not just extraction-and-analysis the way the single-pass reference app does? That
pattern is a better fit for a *smaller*, simpler task — one contract fits in context,
there's one model call to validate, one to compare against a playbook, done. It's also
genuinely more reliable per-call, because there's less room for the model to wander.
This project trades some of that reliability for something that pattern can't do:
decide its own sequence of work, recover from a specific tool error by calling a
different tool, and have a second, independently-reasoning agent catch what the first
one missed. The eval harness exists because that trade needs to be measured, not
assumed.

## License

MIT — see [LICENSE](LICENSE).
