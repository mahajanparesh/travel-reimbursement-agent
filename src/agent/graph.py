"""The agent as a LangGraph state machine.

Flow:  intake -> ground -> agent <-> tools -> finalize -> validate -> gate -> END

* `agent`/`tools` form the ReAct loop: the model (or, in mock mode, a deterministic
  stand-in) decides which tools to call; the tools node executes them.
* `finalize` produces the structured `Decision` (LLM structured output, or the
  deterministic engine in mock mode / on error).
* `validate` reconciles the draft with the authoritative engine; `gate` applies the
  manual-review confidence threshold.
"""

from __future__ import annotations

import json
import operator
import os
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agent.audit import audit_event
from agent.data_store import get_rules
from agent.engine import assemble_authoritative_decision
from agent.grounding import retrieve_policy
from agent.intake import normalize
from agent.llm_client import get_chat_model, is_mock
from agent.models import Claim, Decision
from agent.tools import TOOL_MAP, TOOLS, set_current_claim
from agent.validator import apply_gate, reconcile

MAX_TOOL_ROUNDS = 4
CONFIDENCE_THRESHOLD = float(
    os.getenv("MANUAL_REVIEW_CONFIDENCE_THRESHOLD", get_rules()["confidence_threshold"])
)

SYSTEM_PROMPT = """You are a Travel Reimbursement Approval Agent. Review the employee's \
claim against company policy and return a well-grounded recommendation: Approve, \
Partially Approve, Reject, or Manual Review.

You have tools:
- lookup_policy(topic): fetch policy sections to cite.
- check_limit(category, amount, city_tier, units): per-diem/limit + eligibility for ONE line item.
- check_receipt_completeness(): which required receipts are missing.
- detect_duplicate(): whether any line item duplicates a past claim.
- check_approval_threshold(total_amount): required approver / auto-approval.
- validate_decision(...): sanity-check a draft's arithmetic.

Rules:
- ALWAYS use the tools to obtain limits, eligibility, receipts, duplicates and the approver. NEVER invent limits or amounts.
- Ground every conclusion in policy and cite section ids (e.g. TP-4).
- Deduct amounts over a limit (Partially Approve); reject items in excluded categories.
- Route to Manual Review when a required receipt is missing, a duplicate is suspected, dates conflict, information is missing/contradictory, or you are not confident.
- Prefer Manual Review over forcing a shaky decision."""

FINALIZE_INSTRUCTION = """Using ONLY the tool results gathered above, produce the final \
structured decision. Provide approved_amount, rejected_amount, itemised deductions (each \
with a policy_ref), missing_documents, policy_references (id/title/quote), a confidence \
between 0 and 1, a short explanation, and reason_codes. Do not invent numbers. If evidence \
is missing or conflicting, set decision to 'Manual Review'."""


class AgentState(TypedDict):
    claim: Claim
    policy_context: list
    messages: Annotated[list, add_messages]
    iterations: int
    draft_decision: Optional[Decision]
    decision: Optional[Decision]
    audit: Annotated[list, operator.add]


# --------------------------------------------------------------------------- #
# Prompt rendering
# --------------------------------------------------------------------------- #
def render_claim_prompt(claim: Claim, snippets: list[dict]) -> str:
    lines = [
        f"Claim under review (city tier: {claim.trip.city_tier}, "
        f"total claimed: {claim.total_claimed} {claim.currency}):",
        claim.model_dump_json(indent=2),
        "",
        "Retrieved policy context:",
    ]
    lines += [f"- [{s['id']}] {s['title']}: {s['quote']}" for s in snippets]
    lines.append("")
    lines.append("Use your tools to verify limits, receipts, duplicates and the approval "
                 "threshold. When you have enough evidence, stop calling tools.")
    return "\n".join(lines)


def render_tool_results(messages: list) -> str:
    out = []
    for m in messages:
        if isinstance(m, ToolMessage):
            out.append(f"[{m.name}] {m.content}")
    return "\n".join(out) if out else "(no tool results)"


def _messages_to_audit(messages: list, content_cap: int = 4000, tool_cap: int = 240) -> list:
    """Serialize LangChain messages into audit-friendly dicts (for the trail)."""
    out = []
    for m in messages:
        role = m.__class__.__name__.replace("Message", "").lower()  # system/human/ai/tool
        content = m.content if isinstance(m.content, str) else str(m.content)
        entry: dict = {"role": role}
        if role == "tool":
            entry["name"] = getattr(m, "name", None)
            cap = tool_cap
        else:
            cap = content_cap
        entry["content"] = content[:cap] + ("…" if len(content) > cap else "")
        tcs = getattr(m, "tool_calls", None)
        if tcs:
            entry["tool_calls"] = [{"name": tc.get("name"), "args": tc.get("args", {})} for tc in tcs]
        out.append(entry)
    return out


def _mock_tool_calls(claim: Claim) -> list[dict]:
    """Deterministic stand-in for the LLM's tool-selection step (mock mode)."""
    calls, i = [], 0

    def add(name, args):
        nonlocal i
        calls.append({"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"})
        i += 1

    for topic in sorted({li.category for li in claim.line_items}) + ["receipts", "approval"]:
        add("lookup_policy", {"topic": topic})
    for li in claim.line_items:
        units = li.nights or li.days or 1
        add("check_limit", {"category": li.category, "amount": li.amount,
                            "city_tier": claim.trip.city_tier, "units": units})
    add("check_receipt_completeness", {})
    add("detect_duplicate", {})
    add("check_approval_threshold", {"total_amount": claim.total_claimed})
    return calls


# --------------------------------------------------------------------------- #
# Graph construction
# --------------------------------------------------------------------------- #
def build_graph(chat_model, mode: str):
    is_mock_mode = mode == "mock"

    def intake_node(state: AgentState) -> dict:
        claim = normalize(state["claim"])
        set_current_claim(claim)
        return {"claim": claim, "audit": [audit_event(
            "intake", f"normalized claim {claim.claim_id}",
            {"city_tier": claim.trip.city_tier, "total_claimed": claim.total_claimed})]}

    def ground_node(state: AgentState) -> dict:
        claim = state["claim"]
        snippets = retrieve_policy(claim)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=render_claim_prompt(claim, snippets)),
        ]
        return {"policy_context": snippets, "messages": messages,
                "audit": [audit_event("ground", f"retrieved {len(snippets)} policy section(s)",
                                      {"sections": [s["id"] for s in snippets]})]}

    def agent_node(state: AgentState) -> dict:
        msgs = state["messages"]
        iterations = state.get("iterations", 0) + 1
        if is_mock_mode:
            already_ran = any(isinstance(m, ToolMessage) for m in msgs)
            if not already_ran:
                ai = AIMessage(content="", tool_calls=_mock_tool_calls(state["claim"]))
                note = f"requested {len(ai.tool_calls)} tool(s)"
            else:
                ai = AIMessage(content="Collected all tool results; proceeding to finalize.")
                note = "ready to finalize"
        else:
            try:
                ai = chat_model.bind_tools(TOOLS).invoke(msgs)
                note = (f"requested {len(ai.tool_calls)} tool(s)"
                        if getattr(ai, "tool_calls", None) else "ready to finalize")
            except Exception as exc:  # degrade to deterministic finalize on LLM failure
                ai = AIMessage(content=f"(LLM error: {exc}; finalizing deterministically)")
                note = f"LLM error: {type(exc).__name__}"
        response = {
            "content": ai.content if isinstance(ai.content, str) else str(ai.content),
            "tool_calls": [{"name": tc.get("name"), "args": tc.get("args", {})}
                           for tc in (getattr(ai, "tool_calls", None) or [])],
        }
        return {"messages": [ai], "iterations": iterations,
                "audit": [audit_event("agent", note, {
                    "llm_input": _messages_to_audit(msgs),
                    "llm_response": response,
                })]}

    def tools_node(state: AgentState) -> dict:
        set_current_claim(state["claim"])
        last = state["messages"][-1]
        tool_messages, audit = [], []
        for tc in last.tool_calls:
            name, args = tc["name"], tc.get("args", {})
            tool = TOOL_MAP.get(name)
            try:
                result = tool.invoke(args) if tool else {"error": f"unknown tool {name}"}
            except Exception as exc:  # keep the graph alive on a bad tool call
                result = {"error": str(exc)}
            tool_messages.append(ToolMessage(
                content=json.dumps(result, default=str), tool_call_id=tc["id"], name=name))
            audit.append(audit_event("tool", name, {"args": args, "result": result}))
        return {"messages": tool_messages, "audit": audit}

    def finalize_node(state: AgentState) -> dict:
        claim = state["claim"]
        prompt_audit = None
        if is_mock_mode or chat_model is None:
            draft = assemble_authoritative_decision(claim)
            source = "deterministic-engine (mock)"
        else:
            prompt = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=render_claim_prompt(claim, state["policy_context"])),
                HumanMessage(content="Tool results:\n" + render_tool_results(state["messages"])),
                HumanMessage(content=FINALIZE_INSTRUCTION),
            ]
            prompt_audit = _messages_to_audit(prompt)
            try:
                draft = chat_model.with_structured_output(Decision).invoke(prompt)
                source = "llm-structured-output"
            except Exception as exc:  # reliability fallback
                draft = assemble_authoritative_decision(claim)
                source = f"engine-fallback ({type(exc).__name__})"
        return {"draft_decision": draft,
                "audit": [audit_event("finalize", f"draft via {source}", {
                    "decision": draft.decision,
                    "llm_input": prompt_audit,
                    "response": draft.model_dump(),
                })]}

    def validate_node(state: AgentState) -> dict:
        draft = state["draft_decision"]
        final, issues = reconcile(draft, state["claim"])
        return {"decision": final,
                "audit": [audit_event("validate", "reconciled draft with engine", {
                    "issues": issues,
                    "draft": draft.model_dump(),
                    "final": final.model_dump(),
                })]}

    def gate_node(state: AgentState) -> dict:
        final = apply_gate(state["decision"], CONFIDENCE_THRESHOLD)
        return {"decision": final,
                "audit": [audit_event("gate", f"final decision: {final.decision}",
                                      {"reason_codes": final.reason_codes,
                                       "confidence": final.confidence})]}

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None) and state.get("iterations", 0) <= MAX_TOOL_ROUNDS:
            return "tools"
        return "finalize"

    g = StateGraph(AgentState)
    g.add_node("intake", intake_node)
    g.add_node("ground", ground_node)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_node("finalize", finalize_node)
    g.add_node("validate", validate_node)
    g.add_node("gate", gate_node)

    g.add_edge(START, "intake")
    g.add_edge("intake", "ground")
    g.add_edge("ground", "agent")
    g.add_conditional_edges("agent", should_continue, {"tools": "tools", "finalize": "finalize"})
    g.add_edge("tools", "agent")
    g.add_edge("finalize", "validate")
    g.add_edge("validate", "gate")
    g.add_edge("gate", END)
    return g.compile()


def run_agent(claim: Claim, chat_model=None, mode: Optional[str] = None) -> dict:
    """Run the full agent over one claim and return the final graph state."""
    mode = mode or ("mock" if is_mock() else "live")
    if mode != "mock" and chat_model is None:
        chat_model = get_chat_model()
    claim = normalize(claim)
    set_current_claim(claim)
    graph = build_graph(chat_model, mode)
    init: AgentState = {
        "claim": claim, "policy_context": [], "messages": [],
        "iterations": 0, "draft_decision": None, "decision": None, "audit": [],
    }
    return graph.invoke(init)
