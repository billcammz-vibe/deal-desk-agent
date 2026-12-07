"""Pure scoring functions for the eval harness -- no network calls, no model
objects besides the already-validated Clause/PlaybookVerdict types. Kept separate
from run_eval.py so the metric math itself is unit-tested without spending any
API budget."""

from __future__ import annotations

from dataclasses import dataclass, field

from deal_desk.models import Clause, NegotiationBrief
from eval.gold_utils import RELEVANT_FIELDS


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, other: "Confusion") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.tn += other.tn

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def extraction_confusion(gold_clauses: dict[str, Clause], pred_clauses: dict[str, Clause]) -> Confusion:
    """'found' vs 'not found' as the positive/negative class, one sample per clause type."""
    c = Confusion()
    for ct, gold in gold_clauses.items():
        pred = pred_clauses.get(ct)
        pred_found = bool(pred and pred.found)
        if gold.found and pred_found:
            c.tp += 1
        elif gold.found and not pred_found:
            c.fn += 1
        elif not gold.found and pred_found:
            c.fp += 1
        else:
            c.tn += 1
    return c


@dataclass
class FieldAccuracy:
    matches: int = 0
    total: int = 0

    def add(self, other: "FieldAccuracy") -> None:
        self.matches += other.matches
        self.total += other.total

    @property
    def accuracy(self) -> float:
        return self.matches / self.total if self.total else 1.0


def field_accuracy(gold_clauses: dict[str, Clause], pred_clauses: dict[str, Clause]) -> FieldAccuracy:
    """Among clauses both gold and prediction agree are present, how many of the
    clause-type-specific structured fields (e.g. cap_months, net_days) match exactly."""
    result = FieldAccuracy()
    for ct, gold in gold_clauses.items():
        if not gold.found:
            continue
        pred = pred_clauses.get(ct)
        if pred is None or not pred.found:
            continue
        for field_name in RELEVANT_FIELDS.get(ct, []):
            result.total += 1
            if getattr(gold, field_name) == getattr(pred, field_name):
                result.matches += 1
    return result


@dataclass
class VerdictAccuracy:
    matches: int = 0
    total: int = 0

    def add(self, other: "VerdictAccuracy") -> None:
        self.matches += other.matches
        self.total += other.total

    @property
    def accuracy(self) -> float:
        return self.matches / self.total if self.total else 1.0


def verdict_accuracy(
    gold_verdicts: dict[tuple[str, str], object], brief: NegotiationBrief
) -> VerdictAccuracy:
    pred_by_key = {(v.clause_type.value, v.rule_id): v.status.value for v in brief.playbook_verdicts}
    result = VerdictAccuracy()
    for key, gold_verdict in gold_verdicts.items():
        result.total += 1
        if pred_by_key.get(key) == gold_verdict.status.value:
            result.matches += 1
    return result


def contract_success(
    gold_clauses: dict[str, Clause],
    gold_verdicts: dict[tuple[str, str], object],
    brief: NegotiationBrief,
) -> bool:
    """A contract 'succeeds' only if extraction found/not-found is perfect for all 8
    clause types AND every playbook verdict exactly matches gold -- the brief must
    contain every required finding, not just most of them."""
    pred_clauses = {c.clause_type.value: c for c in brief.clauses}
    for ct, gold in gold_clauses.items():
        pred = pred_clauses.get(ct)
        if bool(gold.found) != bool(pred and pred.found):
            return False

    pred_by_key = {(v.clause_type.value, v.rule_id): v.status.value for v in brief.playbook_verdicts}
    for key, gold_verdict in gold_verdicts.items():
        if pred_by_key.get(key) != gold_verdict.status.value:
            return False

    return True
