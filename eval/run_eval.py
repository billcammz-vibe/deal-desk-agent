"""The eval harness. Runs the real agent (orchestrator + critic, live API calls)
over all 16 synthetic gold contracts and prints a scorecard.

    python -m eval.run_eval
    python -m eval.run_eval --contracts contract_01 contract_02   # quick subset
    python -m eval.run_eval --orchestrator-model claude-opus-5-5

Also runs one extra, clearly-separated measurement per contract that has a
high-severity risk: it deliberately corrupts that risk's severity to "low" in a
copy of the finished brief and re-runs the critic on the corrupted copy, to see
whether an independent review catches a seeded error. This is "critic catch
rate" -- it is not a token/step cost of ordinary use, so it's reported and
counted separately from the main run's averages.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from deal_desk.agent_run import run_agent
from deal_desk.critic import run_critic
from deal_desk.models import Severity
from deal_desk.run_state import RunState
from deal_desk.trace import Trace
from eval.gold_utils import GOLD_DIR, gold_clauses_for, gold_scoring, load_gold
from eval.metrics import Confusion, FieldAccuracy, VerdictAccuracy, contract_success, extraction_confusion, field_accuracy, verdict_accuracy

RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def run_one_contract(contract_id: str, record: dict, *, orchestrator_model, critic_model) -> dict:
    text = (GOLD_DIR / f"{contract_id}.txt").read_text()
    gold_clauses = gold_clauses_for(record)
    gold_verdicts, _gold_risks = gold_scoring(gold_clauses)

    trace = Trace.start(contract_id)
    run_state = RunState(contract_text=text, contract_name=contract_id)

    t0 = time.time()
    agent_result = run_agent(
        run_state, trace, orchestrator_model=orchestrator_model, critic_model=critic_model
    )
    elapsed = time.time() - t0

    pred_clauses = {c.clause_type.value: c for c in agent_result.brief.clauses}
    confusion = extraction_confusion(gold_clauses, pred_clauses)
    fields = field_accuracy(gold_clauses, pred_clauses)
    verdicts = verdict_accuracy(gold_verdicts, agent_result.brief)
    success = contract_success(gold_clauses, gold_verdicts, agent_result.brief)

    fault_eligible = False
    fault_caught = None
    high_risks = [r for r in agent_result.brief.risks if r.severity == Severity.HIGH]
    if high_risks:
        fault_eligible = True
        corrupted = agent_result.brief.model_copy(deep=True)
        target = next(r for r in corrupted.risks if r.severity == Severity.HIGH)
        target.severity = Severity.LOW
        fault_verdict = run_critic(run_state, corrupted, trace, model=critic_model)
        fault_caught = not fault_verdict.approved

    trace.finish("success")
    trace.save()

    return {
        "contract_id": contract_id,
        "confusion": confusion,
        "fields": fields,
        "verdicts": verdicts,
        "success": success,
        "critic_rounds": len(agent_result.critic_history),
        "critic_approved": agent_result.critic_history[-1].approved,
        "fault_eligible": fault_eligible,
        "fault_caught": fault_caught,
        "input_tokens": trace.total_input_tokens,
        "output_tokens": trace.total_output_tokens,
        "tool_calls": trace.tool_call_count,
        "elapsed_seconds": elapsed,
        "run_id": trace.run_id,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--contracts", nargs="*", default=None, help="Subset of contract ids to run.")
    parser.add_argument("--orchestrator-model", default=None)
    parser.add_argument("--critic-model", default=None)
    args = parser.parse_args()

    gold = load_gold()
    contract_ids = sorted(args.contracts or gold.keys())

    overall_confusion = Confusion()
    overall_fields = FieldAccuracy()
    overall_verdicts = VerdictAccuracy()
    successes = 0
    critic_rounds_total = 0
    fault_eligible_count = 0
    fault_caught_count = 0
    input_tokens_total = 0
    output_tokens_total = 0
    tool_calls_total = 0
    rows = []

    for contract_id in contract_ids:
        print(f"\n--- {contract_id} ---")
        row = run_one_contract(
            contract_id,
            gold[contract_id],
            orchestrator_model=args.orchestrator_model,
            critic_model=args.critic_model,
        )
        overall_confusion.add(row["confusion"])
        overall_fields.add(row["fields"])
        overall_verdicts.add(row["verdicts"])
        successes += int(row["success"])
        critic_rounds_total += row["critic_rounds"]
        if row["fault_eligible"]:
            fault_eligible_count += 1
            fault_caught_count += int(bool(row["fault_caught"]))
        input_tokens_total += row["input_tokens"]
        output_tokens_total += row["output_tokens"]
        tool_calls_total += row["tool_calls"]
        rows.append(row)
        print(
            f"  success={row['success']}  f1_so_far={overall_confusion.f1:.2f}  "
            f"tool_calls={row['tool_calls']}  tokens={row['input_tokens']}in/{row['output_tokens']}out"
        )

    n = len(contract_ids)
    print("\n" + "=" * 70)
    print("SCORECARD")
    print("=" * 70)
    print(f"Contracts evaluated:              {n}")
    print(
        f"Clause extraction precision/recall/F1:  "
        f"{overall_confusion.precision:.3f} / {overall_confusion.recall:.3f} / {overall_confusion.f1:.3f}"
        f"   (tp={overall_confusion.tp} fp={overall_confusion.fp} fn={overall_confusion.fn} tn={overall_confusion.tn})"
    )
    print(f"Structured field accuracy:        {overall_fields.accuracy:.3f}  ({overall_fields.matches}/{overall_fields.total})")
    print(f"Playbook-verdict accuracy:        {overall_verdicts.accuracy:.3f}  ({overall_verdicts.matches}/{overall_verdicts.total})")
    print(f"End-to-end task success rate:     {successes / n:.3f}  ({successes}/{n})")
    print(
        f"Critic catch rate (seeded error):  "
        f"{(fault_caught_count / fault_eligible_count) if fault_eligible_count else float('nan'):.3f}  "
        f"({fault_caught_count}/{fault_eligible_count} eligible contracts)"
    )
    correct = [r for r in rows if r["success"]]
    false_alarms = sum(not r["critic_approved"] for r in correct)
    print(f"Critic false alarms:               {false_alarms}/{len(correct)} correct final briefs rejected")
    print(f"Avg critic rounds per contract:   {critic_rounds_total / n:.2f}")
    print(f"Avg tool calls per contract:       {tool_calls_total / n:.2f}")
    print(f"Avg tokens per contract:           {input_tokens_total / n:.0f} in / {output_tokens_total / n:.0f} out")

    RESULTS_PATH.write_text(
        json.dumps(
            {
                "contracts_evaluated": n,
                "precision": overall_confusion.precision,
                "recall": overall_confusion.recall,
                "f1": overall_confusion.f1,
                "field_accuracy": overall_fields.accuracy,
                "verdict_accuracy": overall_verdicts.accuracy,
                "success_rate": successes / n,
                "critic_catch_rate": (fault_caught_count / fault_eligible_count) if fault_eligible_count else None,
                "fault_eligible_count": fault_eligible_count,
                "fault_caught_count": fault_caught_count,
                "critic_false_alarms": false_alarms,
                "avg_critic_rounds": critic_rounds_total / n,
                "avg_tool_calls": tool_calls_total / n,
                "avg_input_tokens": input_tokens_total / n,
                "avg_output_tokens": output_tokens_total / n,
                "rows": [{k: v for k, v in row.items() if k not in ("confusion", "fields", "verdicts")} for row in rows],
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nFull results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
