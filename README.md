# Deal Desk Agent

[![tests](https://github.com/billcammz-vibe/deal-desk-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/billcammz-vibe/deal-desk-agent/actions/workflows/ci.yml)

Reads a SaaS contract, flags the terms that break your company's rules, and drafts replacement wording, for teams that review vendor contracts before signing.

![The app showing an original liability clause, the suggested replacement, and the reason for the change](docs/screenshot.png)

*A real run on a synthetic contract from this repo.*

There is no hosted demo. It runs locally with your own Anthropic API key.

## The problem

Someone buying software has to check each contract for the same things: liability caps, notice periods, auto-renewal, who owns the work. It is slow, and it is easy to miss a clause that isn't there at all. This project does the first pass and hands a person a list of risks with suggested edits.

## How it works

```mermaid
flowchart LR
    A[Contract<br/>.txt or .pdf] --> B[Orchestrator agent<br/>picks which tool to call]
    B <--> C[5 tools<br/>extract, look up rule,<br/>score risk, redline, assemble]
    B --> D[Critic agent<br/>reviews the draft]
    D -->|revise, once at most| B
    D --> E[Brief<br/>risks + suggested edits]
```

1. The **orchestrator** is a model in a loop. It chooses which of the five tools to call and in what order.
2. A model extracts 8 clause types and drafts the new wording. **Plain Python scores the risk** against the rules in [`playbook.yaml`](playbook.yaml).
3. The **critic** is a separate model call that sees only the contract, the rules and the draft. It marks each check as passed or failed, and any failure sends the draft back once.
4. The command line asks before it saves the brief. The web page shows the brief and offers a download.

## Results

**Unit tests:** 87 passing, with no API key or network needed.

```bash
pytest
```

**Live eval:** runs the full agent on 16 contracts and compares the output with known answers. The contracts are synthetic and the company names are made up. This calls the API and costs money.

```bash
python -m eval.run_eval --contracts contract_01   # one contract
python -m eval.run_eval                           # all 16
```

Results from 2026-12-22, all 16 contracts, Claude Haiku 5.5 for every step:

| What was measured | Result |
|---|---|
| Found, or correctly reported missing, each clause | 128 of 128 |
| Exact details right (days, percentages, scope) | 130 of 151 (86%) |
| Rule checks right (meets, breaks or missing) | 138 of 144 (96%) |
| Contracts with every clause and rule check right | 11 of 16 (69%) |
| Correct final briefs the critic approved | 10 of 11 |
| Wrong final briefs the critic rejected | 5 of 5 |
| Planted severity errors the critic caught | 14 of 14 |
| Cost of the full run | about $0.11 |

Finding a clause is the easy part. Getting every detail right is harder, which is why a person still needs to check the output.

**The critic used to reject everything.** An earlier version caught every planted error, but it also rejected all 16 first drafts and all 16 revisions, so its verdict meant nothing. It had never been given the rules it was told to check. It now gets them, and code turns its pass/fail checks into the verdict. I tuned it on these same 16 contracts, so expect it to do worse on new ones.

**It also found a bug.** All five wrong briefs say Delaware law breaks a rule that allows Delaware. The contract says "State of Delaware", and the rule check only accepts an exact match.

This is one run, and results will vary a little each time.

## One hard problem

**How do you test an agent when the model's output can change on every run?**

I split the work. The model does the reading and writing, and ordinary code decides whether a term breaks a rule. The same clause data always gets the same risk score, so that part has exact unit tests.

The eval contracts are generated from structured data, and that same data is the answer key. No one labels the contracts by hand, so the labels can't drift from the text. See [`scoring.py`](deal_desk/scoring.py) and [`generate_eval_set.py`](eval/generate_eval_set.py).

## Quick start

Needs Python 3.11 or newer.

```bash
git clone https://github.com/billcammz-vibe/deal-desk-agent.git
cd deal-desk-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                    # works without an API key

cp .env.example .env      # then add your ANTHROPIC_API_KEY
streamlit run streamlit_app.py
```

Or use the command line:

```bash
python -m deal_desk run eval/gold/contract_01.txt
```

## Tech choices

| Choice | Why |
|---|---|
| Python | One language for the agent, the eval and the web page |
| Anthropic API, no agent framework | The agent loop is short enough to read in [one file](deal_desk/orchestrator.py) |
| Claude Haiku 5.5 by default | Keeps the cost of a run low |
| Pydantic | Checks extracted clauses and the final brief before they are used |
| YAML playbook | Rule limits can change without touching the code |
| Streamlit | A working web page in one file |

## Known limits

- This is a portfolio project, not legal advice. A person should check every result.
- The rule check treats "State of Delaware" and "Delaware" as different places, so it can flag an allowed state. The critic notices, but a revision can't fix it.
- If the critic rejects the second draft too, the brief is still saved, with no warning in the file.
- If a clause is extracted again during a revision, the brief can keep its old risk score.
- The command line asks for approval before it prints the brief. The web page has no approval step.
- Stay on the default model. The critic forces a specific tool call, which Claude Sonnet 5.5 rejects with an error. Anthropic's docs say Opus 5.5 does too.
- Scanned PDFs aren't supported, and there is no warning when a PDF has no readable text.
- It covers 8 clause types and one customer-side playbook. It has only been evaluated on synthetic contracts.

## License

MIT. See [LICENSE](LICENSE).
