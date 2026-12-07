import json

from deal_desk.models import Clause
from eval.generate_eval_set import CLAUSE_LIBRARY, N_CONTRACTS, build_contract


def test_every_contract_has_all_eight_clause_types():
    for i in range(N_CONTRACTS):
        _, record = build_contract(i)
        assert set(record["clauses"].keys()) == set(CLAUSE_LIBRARY.keys())


def test_gold_fields_are_valid_clause_objects():
    """Every gold clause record must itself be a valid Clause -- if a variant's
    hand-written gold_fields ever drift from the schema, this catches it immediately."""
    for i in range(N_CONTRACTS):
        _, record = build_contract(i)
        for ct, fields in record["clauses"].items():
            clean = {k: v for k, v in fields.items() if not k.startswith("_")}
            if clean["found"]:
                clean.setdefault("source_text", "placeholder")
            clean.setdefault("summary", "placeholder")
            Clause.model_validate(clean)  # raises on failure


def test_variant_rotation_covers_every_variant_at_least_once_per_clause_type():
    counts: dict[str, set[str]] = {ct: set() for ct in CLAUSE_LIBRARY}
    for i in range(N_CONTRACTS):
        _, record = build_contract(i)
        for ct, fields in record["clauses"].items():
            counts[ct].add(fields["_variant"])
    for ct, variants in CLAUSE_LIBRARY.items():
        assert counts[ct] == set(variants.keys()), f"{ct} never saw every variant"


def test_missing_variant_produces_no_section_text():
    for i in range(N_CONTRACTS):
        text, record = build_contract(i)
        for ct, fields in record["clauses"].items():
            if fields["_variant"] == "missing":
                heading = CLAUSE_LIBRARY[ct]["missing"][0].upper()
                assert f"{heading}." not in text
