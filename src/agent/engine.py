"""Deterministic decision engine — the authoritative business logic.

`assemble_authoritative_decision` computes the correct decision for a claim purely
from code (no LLM). It is used:
* as the source of truth the validator reconciles the LLM's draft against, and
* as the finalizer in mock mode (zero-credential runs + reproducible tests).

Keeping the money math here guarantees business correctness regardless of the LLM.
"""

from __future__ import annotations

from agent.data_store import get_section
from agent.models import Claim, Decision, Deduction, PolicyRef
from agent.tools import (
    _check_approval_core,
    _check_limit_core,
    _check_receipts_core,
    _detect_duplicate_core,
)


def _units_for(li) -> int:
    if li.category == "lodging":
        return li.nights or 1
    if li.category in ("meals", "local_transport"):
        return li.days or 1
    return 1


def _date_conflicts(claim: Claim) -> list[dict]:
    """Line items whose date falls outside the trip window (ISO dates compare lexically)."""
    start, end = claim.trip.start_date, claim.trip.end_date
    out = []
    for li in claim.line_items:
        if li.date and start and end and not (start <= li.date <= end):
            out.append({"line_item_id": li.id, "date": li.date,
                        "trip_window": f"{start}..{end}", "description": li.description})
    return out


def _sorted_ids(ids: set[str]) -> list[str]:
    def key(sid: str):
        try:
            return int(sid.split("-")[1])
        except (IndexError, ValueError):
            return 999
    return sorted(ids, key=key)


def _rupees(x: float) -> str:
    return f"₹{x:,.0f}"


def _build_explanation(decision, approved, rejected, deductions, missing_docs,
                       dup, conflicts, approval, claim) -> str:
    n = len(claim.line_items)
    approver = approval["approver"]
    approver_note = (
        " Auto-approvable." if approval["auto_approvable"]
        else f" Requires {approver.replace('_', ' ')} approval."
    )
    if decision == "Approve":
        return (f"All {n} line item(s) are eligible and within policy limits, and required "
                f"receipts are attached. Approved {_rupees(approved)} in full.{approver_note}")
    if decision == "Partially Approve":
        parts = "; ".join(
            f"{d.line_item} −{_rupees(d.amount)} ({d.reason}, {d.policy_ref})" for d in deductions
        )
        return (f"Approved {_rupees(approved)}; deducted {_rupees(rejected)} across "
                f"{len(deductions)} item(s): {parts}.{approver_note}")
    if decision == "Reject":
        return (f"No reimbursable amount: all claimed items fall under excluded categories "
                f"(see TP-2). Rejected {_rupees(rejected)}.")
    # Manual Review
    reasons = []
    if missing_docs:
        reasons.append(f"missing receipt(s) for {len(missing_docs)} material item(s)")
    if dup["is_duplicate"]:
        ids = ", ".join(sorted({m["matched_claim_id"] for m in dup["matches"]}))
        reasons.append(f"suspected duplicate of {ids}")
    if conflicts:
        reasons.append(f"{len(conflicts)} expense date(s) outside the trip window")
    reason_text = "; ".join(reasons) if reasons else "insufficient/low-confidence evidence"
    return (f"Routed to Manual Review — {reason_text}. Provisional reimbursable amount "
            f"{_rupees(approved)} pending human confirmation.")


def assemble_authoritative_decision(claim: Claim) -> Decision:
    """Compute the correct decision for `claim` deterministically."""
    tier = claim.trip.city_tier or "tier_3"
    total = claim.total_claimed if claim.total_claimed is not None else claim.compute_total()

    deductions: list[Deduction] = []
    approved = 0.0
    policy_ids: set[str] = set()

    for li in claim.line_items:
        res = _check_limit_core(li.category, li.amount, tier, _units_for(li))
        policy_ids.add(res["policy_ref"])
        label = li.description or li.id
        if not res["eligible"]:
            deductions.append(Deduction(
                line_item=label, amount=round(li.amount, 2),
                reason=f"Ineligible category: {li.category}", policy_ref=res["policy_ref"]))
        else:
            approved += res["allowed"]
            if res["overage"] > 0:
                unit_word = "night" if li.category == "lodging" else "day"
                reason = (f"Exceeds {res['basis']} cap" if li.category in ("airfare", "misc")
                          else f"Exceeds cap ({res['basis']} per {unit_word} basis)")
                deductions.append(Deduction(
                    line_item=label, amount=res["overage"],
                    reason=reason, policy_ref=res["policy_ref"]))

    approved = round(approved, 2)
    rejected = round(sum(d.amount for d in deductions), 2)

    receipts = _check_receipts_core(claim)
    dup = _detect_duplicate_core(claim)
    conflicts = _date_conflicts(claim)
    approval = _check_approval_core(total)

    reason_codes: list[str] = []
    missing_docs: list[str] = []

    # Manual-review triggers are collected together (a claim can hit several).
    if receipts["missing"]:
        reason_codes.append("RECEIPT_MISSING")
        policy_ids.update({"TP-7", "TP-10"})
        for m in receipts["missing"]:
            missing_docs.append(
                f"{m['category'].replace('_', ' ').title()} receipt "
                f"({_rupees(m['amount'])}) — {m['description']}")
    if dup["is_duplicate"]:
        reason_codes.append("POSSIBLE_DUPLICATE")
        policy_ids.update({"TP-9", "TP-10"})
    if conflicts:
        reason_codes.append("POLICY_CONFLICT")
        policy_ids.add("TP-10")

    if reason_codes:  # any manual-review trigger fired
        decision = "Manual Review"
        confidence = 0.5
    elif approved <= 0:
        decision = "Reject"
        reason_codes.append("INELIGIBLE_CATEGORY")
        policy_ids.add("TP-2")
        confidence = 0.9
    elif rejected > 0:
        decision = "Partially Approve"
        if any("Ineligible" in d.reason for d in deductions):
            reason_codes.append("INELIGIBLE_ITEM")
        if any("Exceeds" in d.reason for d in deductions):
            reason_codes.append("LIMIT_EXCEEDED")
        confidence = 0.9
    else:
        decision = "Approve"
        reason_codes.append("WITHIN_POLICY")
        confidence = 0.95

    policy_refs = [PolicyRef(**get_section(pid)) for pid in _sorted_ids(policy_ids) if get_section(pid)]
    explanation = _build_explanation(decision, approved, rejected, deductions,
                                     missing_docs, dup, conflicts, approval, claim)

    return Decision(
        decision=decision,
        approved_amount=approved,
        rejected_amount=rejected,
        deductions=deductions,
        missing_documents=missing_docs,
        policy_references=policy_refs,
        confidence=confidence,
        explanation=explanation,
        reason_codes=reason_codes,
    )
