from deal_desk.models import ClauseType
from deal_desk.playbook import load_playbook


def test_playbook_loads_nine_rules():
    pb = load_playbook()
    assert len(pb.rules) == 9


def test_every_clause_type_has_at_least_one_rule():
    pb = load_playbook()
    for ct in ClauseType:
        assert pb.rules_for(ct.value), f"no rule for {ct.value}"


def test_termination_has_two_rules():
    pb = load_playbook()
    assert len(pb.rules_for("termination")) == 2


def test_unknown_clause_type_returns_empty_list():
    pb = load_playbook()
    assert pb.rules_for("not_a_real_type") == []


def test_load_playbook_is_cached_singleton():
    assert load_playbook() is load_playbook()
