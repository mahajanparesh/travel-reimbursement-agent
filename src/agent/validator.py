"""Validation + the manual-review gate.

`reconcile` checks the LLM's draft decision against the deterministic engine (the
source of truth). If they agree, the richer LLM output is kept; if they disagree,
the authoritative result wins and the discrepancy is logged. `apply_gate` enforces
the confidence threshold, downgrading low-confidence decisions to Manual Review.
"""

from __future__ import annotations

from agent.engine import assemble_authoritative_decision
from agent.models import Claim, Decision
from agent.tools import _validate_core


def reconcile(draft: Decision, claim: Claim) -> tuple[Decision, list[str]]:
    """Reconcile an LLM draft against the authoritative engine result."""
    truth = assemble_authoritative_decision(claim)
    total = claim.total_claimed if claim.total_claimed is not None else claim.compute_total()
    issues: list[str] = []

    consistent = (
        draft.decision == truth.decision
        and abs(draft.approved_amount - truth.approved_amount) <= 1.0
        and abs(draft.rejected_amount - truth.rejected_amount) <= 1.0
    )

    if consistent:
        final = draft
    else:
        issues.append(
            f"Model draft '{draft.decision}' (approved {draft.approved_amount}, "
            f"rejected {draft.rejected_amount}) reconciled to authoritative "
            f"'{truth.decision}' (approved {truth.approved_amount}, "
            f"rejected {truth.rejected_amount})."
        )
        final = truth.model_copy(deep=True)
        if draft.explanation and draft.explanation.strip():
            final.explanation = f"{truth.explanation} [Model draft adjusted: {draft.explanation}]"
        if "VALIDATION_ADJUSTED" not in final.reason_codes:
            final.reason_codes = final.reason_codes + ["VALIDATION_ADJUSTED"]

    v = _validate_core(final.approved_amount, final.rejected_amount, total, final.decision)
    issues += v["issues"]
    return final, issues


def apply_gate(final: Decision, threshold: float) -> Decision:
    """Downgrade to Manual Review when confidence is below the threshold."""
    if final.decision != "Manual Review" and final.confidence < threshold:
        codes = list(final.reason_codes)
        if "LOW_CONFIDENCE" not in codes:
            codes.append("LOW_CONFIDENCE")
        return final.model_copy(update={"decision": "Manual Review", "reason_codes": codes})
    return final
