"""CLI entrypoint: `python -m deal_desk run <contract-file> [--auto-approve]`"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from deal_desk.guardrails import ApprovalDenied, auto_approve, cli_prompt_approve
from deal_desk.ingest import load_contract_text
from deal_desk.pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="deal-desk")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Analyze a contract and produce a negotiation brief.")
    run_parser.add_argument("contract", type=str, help="Path to a .txt or .pdf contract.")
    run_parser.add_argument("--auto-approve", action="store_true", help="Skip the interactive approval prompt.")
    run_parser.add_argument("--name", type=str, default=None, help="Contract name (default: filename).")

    args = parser.parse_args(argv)

    if args.command == "run":
        contract_path = Path(args.contract)
        contract_text = load_contract_text(contract_path)
        contract_name = args.name or contract_path.stem
        approval = auto_approve if args.auto_approve else cli_prompt_approve

        try:
            result = run_pipeline(contract_text, contract_name, approval_callback=approval)
        except ApprovalDenied:
            print("\nExport was not approved. Trace was still saved.")
            return 1

        print("\n" + "=" * 70)
        print(f"NEGOTIATION BRIEF -- {result.brief.contract_name}")
        print("=" * 70)
        print(result.brief.summary)
        print(f"\nRisks: {len(result.brief.risks)}  Redlines: {len(result.brief.redlines)}")
        for risk in sorted(result.brief.risks, key=lambda r: r.severity.value):
            print(f"  [{risk.severity.value.upper():6s}] {risk.clause_type.value}: {risk.rationale}")
        print(f"\nCritic rounds: {len(result.critic_history)}")
        print(f"Exported to: {result.exported_path}")
        print(f"Trace saved to: traces/{result.trace.run_id}.json")
        print(f"Tokens used: {result.trace.total_input_tokens} in / {result.trace.total_output_tokens} out")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
