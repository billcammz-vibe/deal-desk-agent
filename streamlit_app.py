"""Streamlit UI: paste or upload a contract, watch the orchestrator + critic work
step by step, then view the final negotiation brief. One file, by design.

Run with: streamlit run streamlit_app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from deal_desk.agent_run import run_agent
from deal_desk.ingest import load_contract_text
from deal_desk.run_state import RunState
from deal_desk.trace import StepLog, Trace

load_dotenv()

st.set_page_config(page_title="Deal Desk Agent", page_icon="\U0001f4c4", layout="wide")
st.title("Deal Desk Agent")
st.caption(
    "Multi-agent contract review: an orchestrator calls tools to extract clauses, "
    "check them against a playbook, assess risk, and draft redlines; a critic "
    "reviews the result before it's final."
)

with st.sidebar:
    st.subheader("Input")
    uploaded = st.file_uploader("Upload a contract", type=["txt", "pdf"])
    pasted = st.text_area("...or paste contract text", height=200)
    contract_name = st.text_input("Contract name", value="pasted-contract")
    run_clicked = st.button("Run deal desk agent", type="primary")

live_log = st.container()
result_area = st.container()


class StreamlitTrace(Trace):
    """A Trace whose console-print step also renders into the Streamlit page live,
    so the agent's reasoning is visible turn by turn, not just at the end."""

    def __init__(self, *args, placeholder=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._placeholder = placeholder
        self._lines: list[str] = []

    def log(self, step: StepLog, *, console: bool = True) -> None:
        super().log(step, console=False)
        if not console:
            return
        if step.kind == "tool_call":
            self._lines.append(f"**{step.agent}** → `{step.tool_name}({step.tool_args})`")
            if step.tool_result_summary:
                self._lines.append(f"&nbsp;&nbsp;&nbsp;&nbsp;↳ {step.tool_result_summary}")
        else:
            self._lines.append(f"**{step.agent}** — {step.kind}: {step.detail}")
        if self._placeholder is not None:
            self._placeholder.markdown("\n\n".join(self._lines))


def _get_contract_text() -> tuple[str, str] | None:
    if uploaded is not None:
        suffix = Path(uploaded.name).suffix or ".txt"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name
        return load_contract_text(tmp_path), (contract_name or uploaded.name)
    if pasted.strip():
        return pasted, (contract_name or "pasted-contract")
    return None


if run_clicked:
    loaded = _get_contract_text()
    if loaded is None:
        st.error("Upload a file or paste contract text first.")
    else:
        text, name = loaded
        with live_log:
            st.subheader("Agent trace (live)")
            placeholder = st.empty()

        trace = StreamlitTrace.start(name)
        trace._placeholder = placeholder  # type: ignore[attr-defined]
        run_state = RunState(contract_text=text, contract_name=name)

        with st.spinner("Running orchestrator + critic..."):
            try:
                agent_result = run_agent(run_state, trace)
            except Exception as exc:  # noqa: BLE001 - surfaced to the UI, not swallowed
                trace.finish("error")
                st.error(f"Run failed: {exc}")
                raise
        trace.finish("success")
        saved_path = trace.save()

        with result_area:
            st.subheader(f"Negotiation brief — {agent_result.brief.contract_name}")
            st.write(agent_result.brief.summary)

            col1, col2, col3 = st.columns(3)
            col1.metric("Risks flagged", len(agent_result.brief.risks))
            col2.metric("Redlines drafted", len(agent_result.brief.redlines))
            col3.metric("Critic rounds", len(agent_result.critic_history))

            st.markdown("#### Risks")
            for risk in sorted(agent_result.brief.risks, key=lambda r: r.severity.value):
                st.markdown(f"**[{risk.severity.value.upper()}] {risk.clause_type.value}** — {risk.rationale}")

            st.markdown("#### Redlines")
            for redline in agent_result.brief.redlines:
                with st.expander(redline.clause_type.value):
                    st.markdown(f"**Original:** {redline.original_text or '_(not found in contract)_'}")
                    st.markdown(f"**Suggested:** {redline.suggested_text}")
                    st.markdown(f"**Why:** {redline.rationale}")

            st.markdown("#### Playbook scorecard")
            st.dataframe(
                [
                    {"clause_type": v.clause_type.value, "rule_id": v.rule_id, "status": v.status.value, "gap": v.gap}
                    for v in agent_result.brief.playbook_verdicts
                ],
                use_container_width=True,
            )

            st.download_button(
                "Download brief as JSON",
                data=agent_result.brief.model_dump_json(indent=2),
                file_name=f"{name}-brief.json",
                mime="application/json",
            )
            st.caption(
                f"Trace saved to `{saved_path}` — "
                f"{trace.total_input_tokens} input / {trace.total_output_tokens} output tokens, "
                f"{trace.tool_call_count} tool calls."
            )
