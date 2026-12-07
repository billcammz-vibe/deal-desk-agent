# CLAUDE.md — working agreement for this repo

Project instructions for Claude Code. Read this before making changes.

## What this is

A multi-agent contract "deal-desk." An **orchestrator** agent runs a reason → tool-call →
observe loop over the Anthropic tool-use API and produces a validated `NegotiationBrief`; a
separate **critic** agent reviews the draft and can trigger one revision pass. Correctness is
measured by an eval harness (`eval/`) and unit tests (`tests/`).

Python 3.11+. Package lives in `deal_desk/`.

## How I want you to work

- **Small, reviewable changes.** One logical change at a time, each easy to read in a diff and
  roll back. Don't bundle a refactor with a behaviour change.
- **Tests gate every change.** Run `pytest` before you consider a change done. If you change
  behaviour, add or update a test in the same change. Never weaken or delete a test to make it pass.
- **Propose, then build.** For anything beyond a small fix, state the plan and the files you'll
  touch first. Ask only if a decision is genuinely blocking.
- **Don't guess the codebase.** Read the module you're editing (and `models.py`) before changing
  it. Match the existing style; don't reformat files you aren't changing.

## Commands

```bash
# install (dev)
pip install -r requirements-dev.txt

# run the agent on a contract (writes a brief; --auto-approve skips the gate)
python -m deal_desk run eval/gold/contract_01.txt --auto-approve

# UI
streamlit run streamlit_app.py

# eval harness (LIVE API calls — needs ANTHROPIC_API_KEY, costs tokens)
python -m eval.run_eval
python -m eval.run_eval --contracts contract_01 contract_02   # quick subset

# tests (NO API key, NO network — must stay that way)
pytest
```

## Architecture & invariants — do not break these

- **`deal_desk/models.py` is the single source of truth.** Every structured shape is a Pydantic
  model. Raw model/tool output is parsed through these before anything downstream touches it.
  Unvalidated model output must never reach `scoring.py`, the brief, or the eval harness.
- **The orchestrator decides the tool sequence.** `orchestrator.py` uses `tool_choice: auto`.
  Never hardcode or script the order of tool calls — that's the whole point of the project.
- **Deterministic vs LLM split is deliberate.** `scoring.py` (playbook matching + risk severity)
  and `finalize_brief` are pure/deterministic so the eval harness can score them exactly. Keep
  judgement in the LLM-backed tools (`extract_clauses`, `draft_redline`); keep rules deterministic.
- **Big payloads live in `RunState`, not the message history.** Tools return a short string
  observation and mutate `RunState` in place. Don't round-trip large JSON through the model's context.
- **Side effects only behind the approval gate.** Writing/exporting a brief happens in
  `pipeline.py` behind `require_approval`. `agent_run.py` and the eval harness never export.
  Don't add a new side effect anywhere else, and don't bypass the gate.
- **All transient API calls go through `llm.py`** (retry/backoff). Don't call the Anthropic SDK
  directly from other modules.

## Conventions

- `from __future__ import annotations` at the top of every module; full type hints.
- A short module docstring saying what the file is responsible for (match the existing ones).
- New structured data = a new/extended Pydantic model in `models.py`, never a bare dict passed around.
- A new orchestrator tool: add it in `tools.py`, register it in `ORCHESTRATOR_TOOLS`, parse its
  args through a Pydantic model, return a short observation + mutate `RunState`, and add a test.

## Testing mindset

- Unit tests must run with **no API key and no network** — mock or avoid the LLM. The live
  behaviour is covered by the eval harness, not by `pytest`.
- Cover the awkward cases, not just the happy path: invalid/garbled model output and the repair
  retry, transient-error retries, duplicate or repeated tool calls, and boundary values
  (rounding, empty inputs, a clause type that's missing).
- When you fix a bug, first add a test that fails for that bug, then fix it.

## Safety / secrets

- **Never commit secrets.** `ANTHROPIC_API_KEY` lives in `.env` (git-ignored); `.env.example` is
  the only committed reference. Don't print the key or paste real keys into code, tests, or traces.
- Don't put real or sensitive contracts in the repo — the eval set is synthetic and clearly fictional.
- Models default to `claude-haiku-5-5` to keep runs cheap; don't hardcode a pricier model as the
  default. Model choice is config (`ANTHROPIC_MODEL`, `ANTHROPIC_TOOL_MODEL`), not code.

## Commits & PRs

- Imperative, specific commit subjects ("Add X", "Fix Y"), a short body explaining *why* when it
  isn't obvious.
- Branch per change; open a PR; keep `pytest` green. Don't push straight to `main`.
