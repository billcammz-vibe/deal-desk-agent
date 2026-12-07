"""Loads and validates playbook.yaml. One rule per clause_type (termination has two)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from deal_desk.models import PlaybookRule

DEFAULT_PLAYBOOK_PATH = Path(__file__).resolve().parent.parent / "playbook.yaml"


class Playbook:
    def __init__(self, name: str, version: str, rules: list[PlaybookRule]):
        self.name = name
        self.version = version
        self.rules = rules
        self._by_clause_type: dict[str, list[PlaybookRule]] = {}
        for rule in rules:
            self._by_clause_type.setdefault(rule.clause_type.value, []).append(rule)

    def rules_for(self, clause_type: str) -> list[PlaybookRule]:
        return self._by_clause_type.get(clause_type, [])


@lru_cache(maxsize=1)
def load_playbook(path: Path = DEFAULT_PLAYBOOK_PATH) -> Playbook:
    raw = yaml.safe_load(Path(path).read_text())
    rules = [PlaybookRule.model_validate(r) for r in raw["rules"]]
    return Playbook(name=raw["name"], version=str(raw["version"]), rules=rules)
