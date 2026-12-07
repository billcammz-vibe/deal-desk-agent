"""The five worker tools the orchestrator can call. Two are LLM-backed sub-calls
(extract_clauses, draft_redline) that hand real NLU work to a cheaper model;
lookup_playbook_rule and assess_risk are pure deterministic lookups/comparisons;
finalize_brief is deterministic assembly + validation, with no side effect of its
own (the actual export/write happens later, behind the approval gate in pipeline.py).

Every tool returns a short string observation for the orchestrator's context and
mutates `RunState` in place -- large payloads live in RunState, not in the
back-and-forth message history.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import TypeAdapter, ValidationError

from deal_desk.llm import forced_tool_call, tool_model as default_tool_model
from deal_desk.models import ALL_CLAUSE_TYPES, Clause, ClauseType, NegotiationBrief, Redline
from deal_desk.playbook import load_playbook
from deal_desk.run_state import RunState
from deal_desk.scoring import score_clause
from deal_desk.trace import StepLog, Trace

CLAUSE_TYPE_VALUES = [ct.value for ct in ClauseType]
_CLAUSES_ADAPTER: TypeAdapter[list[Clause]] = TypeAdapter(list[Clause])

# -- Orchestrator-facing tool specs (Anthropic `tools` param) ---------------------

_CLAUSE_TYPE_ENUM_SCHEMA = {"type": "string", "enum": CLAUSE_TYPE_VALUES}

EXTRACT_CLAUSES_TOOL = {
    "name": "extract_clauses",
    "description": (
        "Extract all 8 playbook clause categories from the contract text for this run. "
        "Takes no arguments -- the contract text is already available to this tool. "
        "Call this first, before any other tool."
    ),
    "input_schema": {"type": "object", "properties": {}},
}

LOOKUP_PLAYBOOK_RULE_TOOL = {
    "name": "lookup_playbook_rule",
    "description": (
        "Look up the standard playbook position(s) for one or more clause types. "
        "Returns the preferred position and rationale for each."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "clause_types": {
                "type": "array",
                "items": _CLAUSE_TYPE_ENUM_SCHEMA,
                "description": "One or more clause types to look up. May be all 8 at once.",
            }
        },
        "required": ["clause_types"],
    },
}

ASSESS_RISK_TOOL = {
    "name": "assess_risk",
    "description": (
        "Deterministically compare already-extracted clauses against the playbook and "
        "return a severity + issue type for each. Requires extract_clauses to have run first."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "clause_types": {
                "type": "array",
                "items": _CLAUSE_TYPE_ENUM_SCHEMA,
                "description": "One or more clause types to assess. May be all 8 at once.",
            }
        },
        "required": ["clause_types"],
    },
}

DRAFT_REDLINE_TOOL = {
    "name": "draft_redline",
    "description": (
        "Draft suggested replacement language for clauses that carry a high or medium "
        "risk flag. Requires assess_risk to have run first for each clause type requested. "
        "Clause types with a low/no-risk flag are skipped with a note, not an error."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "clause_types": {
                "type": "array",
                "items": _CLAUSE_TYPE_ENUM_SCHEMA,
            }
        },
        "required": ["clause_types"],
    },
}

FINALIZE_BRIEF_TOOL = {
    "name": "finalize_brief",
    "description": (
        "Assemble and validate the final negotiation brief from everything extracted, "
        "assessed, and drafted so far. Fails with a specific error if any clause type is "
        "missing extraction, risk assessment, or (where required) a redline -- call the "
        "relevant tool again for the types named in the error and retry. This does not "
        "write anything to disk; it only validates and returns the structured brief."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "contract_name": {"type": "string"},
            "summary": {
                "type": "string",
                "description": "2-4 sentence plain-English summary of the deal and its biggest risks.",
            },
        },
        "required": ["contract_name", "summary"],
    },
}

ORCHESTRATOR_TOOLS = [
    EXTRACT_CLAUSES_TOOL,
    LOOKUP_PLAYBOOK_RULE_TOOL,
    ASSESS_RISK_TOOL,
    DRAFT_REDLINE_TOOL,
    FINALIZE_BRIEF_TOOL,
]

# -- LLM sub-call tool specs (used internally, not exposed to the orchestrator) ---

_CLAUSE_FIELD_PROPERTIES = {
    "clause_type": _CLAUSE_TYPE_ENUM_SCHEMA,
    "found": {"type": "boolean"},
    "source_text": {"type": "string", "description": "Verbatim quote. Omit if not found."},
    "summary": {"type": "string", "description": "One-line plain-English paraphrase."},
    "cap_months": {"type": "integer", "description": "liability_cap: lookback window in months."},
    "cap_multiple": {"type": "number", "description": "liability_cap: multiple of fees, e.g. 1.0."},
    "mutual": {"type": "boolean", "description": "liability_cap / indemnification: applies to both parties equally."},
    "cure_period_days": {"type": "integer", "description": "termination: cure period for breach, in days."},
    "convenience_notice_days": {"type": "integer", "description": "termination: notice required to terminate for convenience, in days."},
    "renewal_term_months": {"type": "integer", "description": "auto_renewal: length of each renewal term, in months."},
    "opt_out_notice_days": {"type": "integer", "description": "auto_renewal: notice required to opt out before auto-renewal, in days."},
    "net_days": {"type": "integer", "description": "payment_terms: payment due window, e.g. 30 for Net 30."},
    "late_fee_pct_per_month": {"type": "number", "description": "payment_terms: late fee percentage per month."},
    "survives_termination": {"type": "boolean", "description": "confidentiality: whether obligations survive termination."},
    "jurisdiction": {"type": "string", "description": "governing_law: the named jurisdiction."},
    "assignment_scope": {"type": "string", "enum": ["full", "limited", "none"], "description": "ip_assignment: scope of the IP grant."},
}

SUBMIT_CLAUSES_TOOL = {
    "name": "submit_clauses",
    "description": "Submit exactly one clause object for each of the 8 clause types.",
    "input_schema": {
        "type": "object",
        "properties": {
            "clauses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": _CLAUSE_FIELD_PROPERTIES,
                    "required": ["clause_type", "found", "summary"],
                },
            }
        },
        "required": ["clauses"],
    },
}

SUBMIT_REDLINE_TOOL = {
    "name": "submit_redline",
    "description": "Submit a suggested redline for one clause.",
    "input_schema": {
        "type": "object",
        "properties": {
            "suggested_text": {"type": "string", "description": "The proposed replacement contract language."},
            "rationale": {"type": "string", "description": "One or two sentences on why this change is proposed."},
        },
        "required": ["suggested_text", "rationale"],
    },
}

_EXTRACTION_SYSTEM_PROMPT = f"""You are a contract clause extraction specialist. Given the full \
text of a contract, extract exactly one entry for each of these 8 clause types, in this order: \
{", ".join(CLAUSE_TYPE_VALUES)}.

For each: set found=true only if the contract actually contains language for that clause type, \
and quote it verbatim in source_text. If a clause type is genuinely absent, set found=false, \
leave source_text empty, and write a summary like "no termination clause found". Populate the \
clause-type-specific numeric/boolean fields only when found=true and the contract states them \
explicitly -- do not guess. Submit all 8 via the submit_clauses tool."""


def run_extract_clauses(run_state: RunState, trace: Trace, *, model: str | None = None) -> str:
    model = model or default_tool_model()
    user_message = f"CONTRACT TEXT:\n\n{run_state.contract_text}"

    def _call(extra_instruction: str = "") -> dict:
        msg = user_message if not extra_instruction else f"{user_message}\n\n{extra_instruction}"
        tool_input, response = forced_tool_call(
            model=model,
            system=_EXTRACTION_SYSTEM_PROMPT,
            user_message=msg,
            tool=SUBMIT_CLAUSES_TOOL,
            max_tokens=4096,
        )
        trace.log(
            StepLog(
                agent="extract_clauses(sub-call)",
                kind="message",
                detail=f"model={model}",
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
            console=False,
        )
        return tool_input

    raw = _call()
    try:
        clauses = _CLAUSES_ADAPTER.validate_python(raw.get("clauses", []))
    except ValidationError as exc:
        repair_instruction = (
            "Your previous submission was invalid:\n"
            f"{exc}\n"
            "Resubmit all 8 clauses, fixing the issue above."
        )
        raw = _call(repair_instruction)
        clauses = _CLAUSES_ADAPTER.validate_python(raw.get("clauses", []))  # raises if still bad

    for clause in clauses:
        run_state.clauses[clause.clause_type] = clause

    found = [c.clause_type.value for c in clauses if c.found]
    missing = [c.clause_type.value for c in clauses if not c.found]
    return f"extracted {len(clauses)} clause types. found: {found or 'none'}. missing: {missing or 'none'}."


def run_lookup_playbook_rule(run_state: RunState, clause_types: list[str]) -> str:
    playbook = load_playbook()
    lines = []
    for ct in clause_types:
        rules = playbook.rules_for(ct)
        if not rules:
            lines.append(f"{ct}: no playbook rule on file")
            continue
        for rule in rules:
            lines.append(f"{ct} [{rule.id}]: {rule.preferred_position.strip()}")
    return "\n".join(lines) if lines else "no rules found for the given clause types"


def run_assess_risk(run_state: RunState, clause_types: list[str]) -> str:
    playbook = load_playbook()
    lines = []
    for ct_str in clause_types:
        ct = ClauseType(ct_str)
        clause = run_state.clauses.get(ct)
        if clause is None:
            lines.append(f"{ct_str}: ERROR -- not yet extracted, call extract_clauses first")
            continue
        rules = playbook.rules_for(ct_str)
        verdicts, risks = score_clause(clause, rules)
        run_state.verdicts[ct] = verdicts
        run_state.risks[ct] = risks
        if risks:
            summary = "; ".join(f"{r.severity.value}/{r.issue_type.value}: {r.rationale}" for r in risks)
        else:
            summary = "meets playbook, no risk flagged"
        lines.append(f"{ct_str}: {summary}")
    return "\n".join(lines)


_REDLINE_SYSTEM_PROMPT = (
    "You are a contract negotiator drafting a redline. Given the original clause, the "
    "playbook's preferred position, and why it's flagged as risky, propose specific "
    "replacement contract language (not just a description of the change) via submit_redline."
)


def run_draft_redline(run_state: RunState, trace: Trace, clause_types: list[str], *, model: str | None = None) -> str:
    model = model or default_tool_model()
    playbook = load_playbook()
    lines = []

    for ct_str in clause_types:
        ct = ClauseType(ct_str)
        clause = run_state.clauses.get(ct)
        risks = run_state.risks.get(ct, [])
        if clause is None:
            lines.append(f"{ct_str}: ERROR -- not yet extracted")
            continue
        relevant_risks = [r for r in risks if r.severity.value in ("high", "medium")]
        if not relevant_risks:
            lines.append(f"{ct_str}: skipped, no high/medium risk flag")
            continue

        rules = {r.id: r for r in playbook.rules_for(ct_str)}
        risk = relevant_risks[0]
        rule = rules.get(risk.rule_id)
        user_message = (
            f"Clause type: {ct_str}\n"
            f"Original text: {clause.source_text or '(not found in contract)'}\n"
            f"Playbook preferred position: {rule.preferred_position if rule else 'n/a'}\n"
            f"Risk flagged: {risk.severity.value}/{risk.issue_type.value} -- {risk.rationale}"
        )
        tool_input, response = forced_tool_call(
            model=model,
            system=_REDLINE_SYSTEM_PROMPT,
            user_message=user_message,
            tool=SUBMIT_REDLINE_TOOL,
            max_tokens=1024,
        )
        trace.log(
            StepLog(
                agent="draft_redline(sub-call)",
                kind="message",
                detail=f"model={model} clause_type={ct_str}",
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
            console=False,
        )
        redline = Redline(
            clause_type=ct,
            original_text=clause.source_text,
            suggested_text=tool_input["suggested_text"],
            rationale=tool_input["rationale"],
        )
        run_state.redlines[ct] = redline
        lines.append(f"{ct_str}: drafted redline")

    return "\n".join(lines) if lines else "no redlines drafted"


def run_finalize_brief(run_state: RunState, contract_name: str, summary: str) -> tuple[str, NegotiationBrief | None]:
    missing_extraction = [ct.value for ct in ALL_CLAUSE_TYPES if ct not in run_state.clauses]
    if missing_extraction:
        return f"ERROR: never extracted: {', '.join(missing_extraction)}. Call extract_clauses.", None

    missing_assessment = [ct.value for ct in ALL_CLAUSE_TYPES if ct not in run_state.verdicts]
    if missing_assessment:
        return (
            f"ERROR: never risk-assessed: {', '.join(missing_assessment)}. Call assess_risk.",
            None,
        )

    all_risks = [r for risks in run_state.risks.values() for r in risks]
    all_verdicts = [v for verdicts in run_state.verdicts.values() for v in verdicts]

    try:
        brief = NegotiationBrief(
            contract_name=contract_name,
            summary=summary,
            clauses=list(run_state.clauses.values()),
            risks=all_risks,
            playbook_verdicts=all_verdicts,
            redlines=list(run_state.redlines.values()),
        )
    except ValidationError as exc:
        return f"ERROR: brief failed validation: {exc}. Fix the issue and call finalize_brief again.", None

    run_state.draft_brief = brief
    high = sum(1 for r in all_risks if r.severity.value == "high")
    medium = sum(1 for r in all_risks if r.severity.value == "medium")
    return f"brief finalized: {high} high-severity and {medium} medium-severity risks flagged.", brief


def execute_tool(name: str, args: dict[str, Any], run_state: RunState, trace: Trace) -> tuple[str, bool]:
    """Dispatches an orchestrator tool call. Returns (observation_text, is_error)."""
    try:
        if name == "extract_clauses":
            return run_extract_clauses(run_state, trace), False
        if name == "lookup_playbook_rule":
            return run_lookup_playbook_rule(run_state, args["clause_types"]), False
        if name == "assess_risk":
            return run_assess_risk(run_state, args["clause_types"]), False
        if name == "draft_redline":
            return run_draft_redline(run_state, trace, args["clause_types"]), False
        if name == "finalize_brief":
            text, _brief = run_finalize_brief(run_state, args["contract_name"], args["summary"])
            return text, text.startswith("ERROR")
        return f"ERROR: unknown tool {name}", True
    except Exception as exc:  # noqa: BLE001 - surfaced to the model as a tool error, not a crash
        return f"ERROR: {type(exc).__name__}: {exc}", True
