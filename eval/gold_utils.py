"""Turns a gold.json clause record into the same Clause/PlaybookVerdict/RiskFlag
objects the live system produces, by running the identical deterministic scorer
(deal_desk.scoring) against the gold data. This is what makes "expected playbook
verdict" a derived fact rather than a second, potentially-inconsistent hand label."""

from __future__ import annotations

import json
from pathlib import Path

from deal_desk.models import Clause, PlaybookVerdict, RiskFlag
from deal_desk.playbook import load_playbook
from deal_desk.scoring import score_clause

GOLD_DIR = Path(__file__).resolve().parent / "gold"

RELEVANT_FIELDS: dict[str, list[str]] = {
    "payment_terms": ["net_days", "late_fee_pct_per_month"],
    "termination": ["cure_period_days", "convenience_notice_days"],
    "liability_cap": ["cap_months", "cap_multiple", "mutual"],
    "indemnification": ["mutual"],
    "confidentiality": ["survives_termination"],
    "governing_law": ["jurisdiction"],
    "auto_renewal": ["renewal_term_months", "opt_out_notice_days"],
    "ip_assignment": ["assignment_scope"],
}


def load_gold() -> dict:
    return json.loads((GOLD_DIR / "gold.json").read_text())


def gold_clause(fields: dict, clause_type: str | None = None) -> Clause:
    clean = {k: v for k, v in fields.items() if not k.startswith("_")}
    if clause_type is not None:
        clean.setdefault("clause_type", clause_type)
    if clean.get("found"):
        clean.setdefault("source_text", "(gold reference clause)")
    clean.setdefault("summary", "(gold reference clause)")
    return Clause.model_validate(clean)


def gold_clauses_for(record: dict) -> dict[str, Clause]:
    return {ct: gold_clause(fields, clause_type=ct) for ct, fields in record["clauses"].items()}


def gold_scoring(gold_clauses: dict[str, Clause]) -> tuple[dict[tuple[str, str], PlaybookVerdict], dict[tuple[str, str], RiskFlag]]:
    """Runs the real scorer against gold clause data. Returns verdicts/risks keyed
    by (clause_type, rule_id) for easy comparison against predicted output."""
    playbook = load_playbook()
    verdicts: dict[tuple[str, str], PlaybookVerdict] = {}
    risks: dict[tuple[str, str], RiskFlag] = {}
    for ct, clause in gold_clauses.items():
        rules = playbook.rules_for(ct)
        v_list, r_list = score_clause(clause, rules)
        for v in v_list:
            verdicts[(ct, v.rule_id)] = v
        for r in r_list:
            risks[(r.clause_type.value, r.rule_id)] = r
    return verdicts, risks
