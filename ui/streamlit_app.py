"""Streamlit UI for the Travel Reimbursement Approval Agent.

Run:  streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Make the `agent` package importable when run via `streamlit run`.
sys.path.insert(0, str(ROOT / "src"))

# Load .env BEFORE importing agent modules. `streamlit run` does NOT auto-load
# .env, and some modules read env at import time — without this, LLM_MODE=live
# in .env is ignored and the app falls back to mock mode.
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import streamlit as st

from agent.data_store import BASE_DIR
from agent.graph import run_agent
from agent.intake import load_claim_from_dict, load_claim_from_file
from agent.llm_client import describe_config, is_mock
from agent.run import build_output

CLAIMS_DIR = BASE_DIR / "data" / "claims"
_COLOR = {"Approve": "green", "Partially Approve": "orange",
          "Reject": "red", "Manual Review": "violet"}

st.set_page_config(page_title="Travel Reimbursement Agent", page_icon="🧾", layout="wide")


def render_decision(out: dict) -> None:
    d = out["decision"]
    st.markdown(f"## Decision: :{_COLOR.get(d, 'blue')}[{d}]")
    c1, c2, c3 = st.columns(3)
    c1.metric("Approved", f"₹{out['approved_amount']:,.0f}")
    c2.metric("Rejected", f"₹{out['rejected_amount']:,.0f}")
    c3.metric("Confidence", f"{out['confidence']:.0%}")
    st.progress(min(max(out["confidence"], 0.0), 1.0))

    approver = out["approver"].replace("_", " ")
    st.write(f"**Approver:** {approver} "
             f"({'auto-approvable' if out['auto_approvable'] else 'needs approval'})  ·  "
             f"**Total claimed:** ₹{out['total_claimed']:,.0f}")
    if out["reason_codes"]:
        st.write("**Reason codes:** " + " ".join(f"`{c}`" for c in out["reason_codes"]))

    if out["deductions"]:
        st.markdown("**Deductions**")
        st.table([{
            "Item": x["line_item"], "Amount": f"₹{x['amount']:,.0f}",
            "Reason": x["reason"], "Policy": x["policy_ref"],
        } for x in out["deductions"]])

    if out["missing_documents"]:
        st.warning("**Missing documents:** " + "; ".join(out["missing_documents"]))

    st.info(out["explanation"])

    with st.expander(f"📚 Policy references ({len(out['policy_references'])})"):
        for r in out["policy_references"]:
            st.markdown(f"- **{r['id']} · {r['title']}** — {r['quote']}")


def _collapsed_flow(timeline: list[str]) -> str:
    groups: list[list] = []
    for n in timeline:
        if groups and groups[-1][0] == n:
            groups[-1][1] += 1
        else:
            groups.append([n, 1])
    return " → ".join(f"{n}×{c}" if c > 1 else n for n, c in groups)


def _render_messages(messages: list) -> None:
    for m in messages or []:
        label = f"`{m.get('role', '?')}`"
        if m.get("name"):
            label += f" · tool={m['name']}"
        st.markdown(label)
        if m.get("content"):
            st.code(m["content"])
        if m.get("tool_calls"):
            st.json(m["tool_calls"])


def render_audit(out: dict) -> None:
    audit = out["audit"]
    st.markdown("### 🔍 Audit trail — step by step")
    c1, c2, c3 = st.columns(3)
    c1.metric("Steps", audit["n_steps"])
    c2.metric("Tool calls", audit["n_tools"])
    c3.metric("Elapsed", f"{audit['total_ms']:.0f} ms")
    st.caption("Flow: " + _collapsed_flow(audit["node_timeline"]))
    st.divider()

    for s in audit["steps"]:
        node = s["node"]
        data = s.get("data", {}) or {}
        st.markdown(f"**{s['n']}. {s['icon']} {s['label']}** — {s['title']}")
        meta = f"⏱ +{s['elapsed_ms']} ms"
        if s["detail"]:
            meta += f"  ·  {s['detail']}"
        st.caption(meta)

        if node == "tool" and s["result"] is not None:
            with st.expander("↳ tool input / output"):
                st.markdown("**args**")
                st.json(s["args"] or {})
                st.markdown("**result**")
                st.json(s["result"])

        elif node == "agent":
            resp = data.get("llm_response", {}) or {}
            with st.expander("↳ LLM response & input"):
                st.markdown("**LLM response**")
                if resp.get("content"):
                    st.code(resp["content"])
                if resp.get("tool_calls"):
                    st.markdown("_tool calls the model requested:_")
                    st.json(resp["tool_calls"])
                if not resp.get("content") and not resp.get("tool_calls"):
                    st.caption("(model emitted no text — only tool calls, or none)")
                st.markdown("**LLM input (messages sent to the model)**")
                _render_messages(data.get("llm_input"))

        elif node == "finalize":
            with st.expander("↳ finalize prompt & structured response"):
                st.markdown("**Structured response (draft `Decision`)**")
                st.json(data.get("response", {}))
                if data.get("llm_input"):
                    st.markdown("**Prompt sent to the model**")
                    _render_messages(data.get("llm_input"))
                else:
                    st.caption("Mock mode: produced by the deterministic engine (no LLM prompt).")

        elif node == "validate":
            with st.expander("↳ reconciliation (LLM draft vs. engine-checked final)"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**LLM draft**")
                    st.json(data.get("draft", {}))
                with col2:
                    st.markdown("**Final (after engine check)**")
                    st.json(data.get("final", {}))
                issues = data.get("issues", [])
                st.markdown("**Reconciliation issues**")
                st.write(issues if issues else "none — the LLM draft matched the engine")

    st.divider()
    with st.expander(f"📄 Retrieved policy context ({len(audit['policy_retrieved'])})"):
        for p in audit["policy_retrieved"]:
            st.write(f"- **{p['id']}** · {p['title']}")


# --------------------------------------------------------------------------- #
# Sidebar — input
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("🧾 Reimbursement Agent")
    st.caption("LangGraph + Azure OpenAI · POC")
    st.write(f"**LLM:** `{describe_config()}`")
    if is_mock():
        st.info("Mock mode — deterministic, no credentials.", icon="🔌")
    st.divider()

    source = st.radio("Claim source", ["Sample claim", "Upload JSON", "Paste JSON"])
    claim = None
    error = None
    if source == "Sample claim":
        files = sorted(CLAIMS_DIR.glob("claim_*.json"))
        pick = st.selectbox("Pick a claim", [f.name for f in files])
        if pick:
            claim = load_claim_from_file(CLAIMS_DIR / pick)
    elif source == "Upload JSON":
        up = st.file_uploader("Claim JSON", type="json")
        if up:
            try:
                claim = load_claim_from_dict(json.load(up))
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
    else:
        txt = st.text_area("Paste claim JSON", height=220)
        if txt.strip():
            try:
                claim = load_claim_from_dict(json.loads(txt))
            except Exception as exc:  # noqa: BLE001
                error = str(exc)

    run = st.button("Evaluate claim", type="primary", use_container_width=True,
                    disabled=claim is None)
    if error:
        st.error(f"Invalid claim: {error}")


# --------------------------------------------------------------------------- #
# Main — claim + decision
# --------------------------------------------------------------------------- #
st.title("Travel Reimbursement Approval Agent")

if claim is None:
    st.write("Select or paste a claim in the sidebar, then click **Evaluate claim**.")
else:
    left, right = st.columns([0.9, 1.1])
    with left:
        st.markdown(f"### Claim `{claim.claim_id}`")
        st.write(f"**{claim.employee.name}** ({claim.employee.grade}) · "
                 f"{claim.trip.purpose}, {claim.trip.city}")
        st.table([{
            "Category": li.category, "Description": li.description,
            "Amount": f"₹{li.amount:,.0f}", "Receipt": "✅" if li.receipt else "❌",
        } for li in claim.line_items])
        with st.expander("Raw claim JSON"):
            st.json(claim.model_dump())

    if run:
        with right:
            try:
                with st.spinner("Running agent…"):
                    state = run_agent(claim)
                    out = build_output(claim, state["decision"], state)
            except Exception as exc:  # e.g. missing/invalid Azure creds in live mode
                st.error(f"LLM error: {exc}")
                st.info("Set `LLM_MODE=mock` in .env for a no-credential run, "
                        "or check your Azure OpenAI settings.")
                st.stop()
            render_decision(out)
            st.download_button(
                "⬇️ Download decision JSON",
                data=json.dumps(out, indent=2, ensure_ascii=False),
                file_name=f"{out['claim_id']}_output.json", mime="application/json")
        render_audit(out)
