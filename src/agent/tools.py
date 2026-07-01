"""The agent's tools.

Each tool has two forms:
* a plain ``_*_core`` function holding the deterministic logic (used by the engine,
  the validator, unit tests, and mock mode), and
* a ``@tool``-decorated wrapper that the LLM can call.

Tools that need the whole claim (receipts, duplicates) read the "current claim"
set via :func:`set_current_claim` so the LLM can call them with no arguments.
"""

from __future__ import annotations

import contextvars

from langchain_core.tools import tool

from agent.data_store import get_history, get_rules, lookup_sections
from agent.models import Claim

# The claim currently under review (set before a graph run).
_current_claim: contextvars.ContextVar[Claim | None] = contextvars.ContextVar(
    "current_claim", default=None
)

_POLICY_REF = {"lodging": "TP-4", "meals": "TP-5", "local_transport": "TP-6"}


def set_current_claim(claim: Claim) -> None:
    _current_claim.set(claim)


def get_current_claim() -> Claim | None:
    return _current_claim.get()


# --------------------------------------------------------------------------- #
# Core (deterministic) logic
# --------------------------------------------------------------------------- #
def _lookup_policy_core(topic: str) -> list[dict]:
    return lookup_sections(topic)


def _check_limit_core(category: str, amount: float, city_tier: str = "tier_3", units: int = 1) -> dict:
    rules = get_rules()
    cat = (category or "").lower()
    elig = rules["eligibility"]
    units = max(int(units or 1), 1)

    if cat in elig["excluded"]:
        return {
            "category": category, "eligible": False, "claimed": amount,
            "limit": 0.0, "allowed": 0.0, "overage": amount,
            "within_limit": False, "basis": f"excluded category '{cat}'", "policy_ref": "TP-2",
        }

    limits = rules["limits"]
    if cat in ("lodging", "meals", "local_transport"):
        per_unit = limits[cat][city_tier]
        cap = per_unit * units
        basis = f"{per_unit}/{'night' if cat == 'lodging' else 'day'} × {units} ({city_tier})"
        ref = _POLICY_REF[cat]
    elif cat == "airfare":
        cap = limits["airfare"]["flat"]
        basis = f"flat cap {cap}"
        ref = "TP-3"
    elif cat == "misc":
        cap = limits["misc"]["flat"]
        basis = f"flat cap {cap}"
        ref = "TP-2"
    elif cat in elig["allowed"]:
        cap = amount
        basis = "no explicit cap"
        ref = "TP-1"
    else:
        # Unknown category, not explicitly allowed -> treat as ineligible.
        return {
            "category": category, "eligible": False, "claimed": amount,
            "limit": 0.0, "allowed": 0.0, "overage": amount,
            "within_limit": False, "basis": f"category '{cat}' not in policy", "policy_ref": "TP-2",
        }

    allowed = round(min(amount, cap), 2)
    overage = round(max(0.0, amount - cap), 2)
    return {
        "category": category, "eligible": True, "claimed": amount,
        "limit": round(float(cap), 2), "allowed": allowed, "overage": overage,
        "within_limit": overage <= 0, "basis": basis, "policy_ref": ref,
    }


def _check_receipts_core(claim: Claim) -> dict:
    thr = get_rules()["eligibility"]["receipt_required_above"]
    required, present, missing = [], [], []
    for li in claim.line_items:
        if li.amount > thr:
            required.append(li.id)
            if li.receipt:
                present.append(li.id)
            else:
                missing.append({
                    "line_item_id": li.id, "category": li.category,
                    "description": li.description, "amount": li.amount,
                })
    return {
        "threshold": thr, "required": required, "present": present,
        "missing": missing, "all_present": len(missing) == 0,
    }


def _detect_duplicate_core(claim: Claim) -> dict:
    mf = get_rules()["duplicate_detection"]["match_fields"]  # [vendor, date, amount]
    index: dict[tuple, str] = {}
    for h in get_history():
        for hli in h.get("line_items", []):
            key = tuple(hli.get(f) for f in mf)
            index[key] = h.get("claim_id", "unknown")

    matches = []
    for li in claim.line_items:
        key = tuple(getattr(li, f) for f in mf)
        matched = index.get(key)
        if matched and matched != claim.claim_id:
            matches.append({
                "line_item_id": li.id, "vendor": li.vendor, "date": li.date,
                "amount": li.amount, "matched_claim_id": matched,
            })
    return {"is_duplicate": len(matches) > 0, "matches": matches}


def _check_approval_core(total_amount: float) -> dict:
    for band in get_rules()["approval_matrix"]:
        mx = band.get("max_amount")
        if mx is None or total_amount <= mx:
            return {
                "total": total_amount, "approver": band["approver"],
                "auto_approvable": band["auto_approvable"],
            }
    return {"total": total_amount, "approver": "cfo", "auto_approvable": False}


FOUR_LABELS = {"Approve", "Partially Approve", "Reject", "Manual Review"}


def _validate_core(approved_amount: float, rejected_amount: float,
                   total_claimed: float, decision: str) -> dict:
    issues: list[str] = []
    if decision not in FOUR_LABELS:
        issues.append(f"invalid decision label: {decision!r}")
    if approved_amount < 0 or rejected_amount < 0:
        issues.append("amounts must be non-negative")
    # Approve/Partial/Reject must balance to the total; Manual Review may be provisional.
    if decision != "Manual Review":
        if abs((approved_amount + rejected_amount) - total_claimed) > 1.0:
            issues.append(
                f"approved ({approved_amount}) + rejected ({rejected_amount}) "
                f"!= total ({total_claimed})"
            )
    return {"valid": not issues, "issues": issues}


# --------------------------------------------------------------------------- #
# LLM-facing tools
# --------------------------------------------------------------------------- #
@tool
def lookup_policy(topic: str) -> list:
    """Retrieve relevant travel-policy sections (with citable IDs) for a topic such as
    'lodging', 'meals', 'airfare', 'local transport', 'eligibility', 'receipts',
    'approval', or 'duplicate'. Returns a list of {id, title, quote}."""
    return _lookup_policy_core(topic)


@tool
def check_limit(category: str, amount: float, city_tier: str = "tier_3", units: int = 1) -> dict:
    """Check one expense line against its per-diem/limit and category eligibility.
    `units` is the number of nights (lodging) or days (meals/local_transport); use 1
    for airfare/misc. Returns eligibility, the allowed amount, and any overage."""
    return _check_limit_core(category, amount, city_tier, units)


@tool
def check_receipt_completeness() -> dict:
    """List which line items require a receipt (amount over the policy threshold) and
    which are missing one, for the claim currently under review."""
    claim = get_current_claim()
    if claim is None:
        return {"error": "no claim in context"}
    return _check_receipts_core(claim)


@tool
def detect_duplicate() -> dict:
    """Detect line items in the current claim that duplicate a previously submitted
    claim (same vendor + date + amount). Returns is_duplicate and the matches."""
    claim = get_current_claim()
    if claim is None:
        return {"error": "no claim in context"}
    return _detect_duplicate_core(claim)


@tool
def check_approval_threshold(total_amount: float) -> dict:
    """Look up the required approver for a total claim amount and whether it can be
    auto-approved, per the approval matrix."""
    return _check_approval_core(total_amount)


@tool
def validate_decision(approved_amount: float, rejected_amount: float,
                      total_claimed: float, decision: str) -> dict:
    """Validate a draft decision: label is legal and amounts balance to the total.
    Returns {valid, issues}."""
    return _validate_core(approved_amount, rejected_amount, total_claimed, decision)


TOOLS = [
    lookup_policy,
    check_limit,
    check_receipt_completeness,
    detect_duplicate,
    check_approval_threshold,
    validate_decision,
]
TOOL_MAP = {t.name: t for t in TOOLS}
