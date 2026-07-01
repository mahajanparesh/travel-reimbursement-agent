"""Audit-trail helpers.

Every graph node appends a timestamped event via :func:`audit_event`.
:func:`summarize_audit` turns that log into an ordered, step-by-step trail
(with per-step timing + details) for the CLI and Streamlit UI to render.
"""

from __future__ import annotations

import json
import time

_ICONS = {
    "intake": "📥", "ground": "📚", "agent": "🧠",
    "tool": "🛠️", "finalize": "📝", "validate": "✅", "gate": "🚦",
}
_LABELS = {
    "intake": "Intake", "ground": "Grounding", "agent": "Agent (LLM)",
    "tool": "Tool call", "finalize": "Finalize", "validate": "Validate", "gate": "Gate",
}


def audit_event(node: str, message: str, data: dict | None = None) -> dict:
    return {"node": node, "message": message, "data": data or {}, "ts": time.perf_counter()}


def tool_result_summary(tool: str, result) -> str:
    """A compact one-line summary of a tool's result."""
    if not isinstance(result, (dict, list)):
        return str(result)
    if isinstance(result, list):
        ids = ", ".join(s.get("id", "?") for s in result if isinstance(s, dict))
        return f"{len(result)} section(s): {ids}"
    if "error" in result:
        return f"error: {result['error']}"
    if tool == "check_limit":
        return (f"{result.get('category')}: eligible={result.get('eligible')}, "
                f"allowed={result.get('allowed')}, overage={result.get('overage')}")
    if tool == "check_receipt_completeness":
        return f"missing={len(result.get('missing', []))}, all_present={result.get('all_present')}"
    if tool == "detect_duplicate":
        return f"is_duplicate={result.get('is_duplicate')}, matches={len(result.get('matches', []))}"
    if tool == "check_approval_threshold":
        return f"approver={result.get('approver')}, auto_approvable={result.get('auto_approvable')}"
    if tool == "validate_decision":
        return f"valid={result.get('valid')}, issues={len(result.get('issues', []))}"
    return json.dumps(result, default=str)[:120]


def _step_detail(node: str, data: dict) -> str:
    """A concise detail line for a non-tool step."""
    if node == "intake":
        return f"city_tier={data.get('city_tier')} · total_claimed=₹{data.get('total_claimed')}"
    if node == "ground":
        return "sections: " + ", ".join(data.get("sections", []))
    if node == "finalize":
        return f"draft decision: {data.get('decision')}"
    if node == "validate":
        issues = data.get("issues", [])
        return "no discrepancies with engine" if not issues else (
            f"{len(issues)} adjustment(s): " + "; ".join(issues))
    if node == "gate":
        codes = ", ".join(data.get("reason_codes", [])) or "—"
        return f"confidence={data.get('confidence')} · reason_codes: {codes}"
    return ""


def summarize_audit(state: dict) -> dict:
    """Build the step-by-step audit summary from the raw event log."""
    events = state.get("audit", [])
    t0 = events[0]["ts"] if events else 0.0

    steps = []
    for i, e in enumerate(events, 1):
        node = e["node"]
        data = e.get("data", {})
        if node == "tool":
            args = data.get("args") or {}
            title = f"{e['message']}(" + ", ".join(f"{k}={v}" for k, v in args.items()) + ")"
            detail = tool_result_summary(e["message"], data.get("result"))
        else:
            title = e["message"]
            detail = _step_detail(node, data)
        steps.append({
            "n": i,
            "node": node,
            "icon": _ICONS.get(node, "•"),
            "label": _LABELS.get(node, node.title()),
            "title": title,
            "detail": detail,
            "elapsed_ms": round((e.get("ts", t0) - t0) * 1000, 1),
            "args": data.get("args"),
            "result": data.get("result"),
            "data": data,  # full payload: llm_input/llm_response, finalize response, draft/final...
        })

    tool_events = [e for e in events if e["node"] == "tool"]
    policy = [{"id": p["id"], "title": p["title"]} for p in state.get("policy_context", [])]
    total_ms = round((events[-1]["ts"] - t0) * 1000, 1) if events else 0.0

    return {
        "node_timeline": [e["node"] for e in events],
        "steps": steps,
        "n_steps": len(steps),
        "n_tools": len(tool_events),
        "total_ms": total_ms,
        "policy_retrieved": policy,
    }
