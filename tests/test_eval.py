"""Scenario evaluation: run every sample claim through the full graph (mock mode)
and assert the expected decision + amounts. Doubles as the regression net."""

import os

os.environ["LLM_MODE"] = "mock"  # deterministic, no credentials

import pytest

from agent.data_store import BASE_DIR
from agent.graph import run_agent
from agent.intake import load_claim_from_file

CLAIMS = BASE_DIR / "data" / "claims"

# (file, expected decision, expected approved, expected rejected) ; None = don't assert
CASES = [
    ("claim_01.json", "Approve", 6800, 0),
    ("claim_02.json", "Partially Approve", 35700, 6000),
    ("claim_03.json", "Reject", 0, 7800),
    ("claim_04.json", "Manual Review", None, None),
    ("claim_05.json", "Manual Review", None, None),
]


@pytest.mark.parametrize("fname,decision,approved,rejected", CASES)
def test_sample_decision(fname, decision, approved, rejected):
    claim = load_claim_from_file(CLAIMS / fname)
    d = run_agent(claim, mode="mock")["decision"]
    assert d.decision == decision
    if approved is not None:
        assert abs(d.approved_amount - approved) < 1
    if rejected is not None:
        assert abs(d.rejected_amount - rejected) < 1


def test_manual_review_missing_receipt():
    d = run_agent(load_claim_from_file(CLAIMS / "claim_04.json"), mode="mock")["decision"]
    assert "RECEIPT_MISSING" in d.reason_codes
    assert d.missing_documents


def test_manual_review_duplicate_and_conflict():
    d = run_agent(load_claim_from_file(CLAIMS / "claim_05.json"), mode="mock")["decision"]
    assert "POSSIBLE_DUPLICATE" in d.reason_codes
    assert "POLICY_CONFLICT" in d.reason_codes


def test_structured_output_has_all_required_fields():
    d = run_agent(load_claim_from_file(CLAIMS / "claim_02.json"), mode="mock")["decision"]
    for field in ("decision", "approved_amount", "rejected_amount", "deductions",
                  "missing_documents", "policy_references", "confidence", "explanation"):
        assert hasattr(d, field)
    assert d.policy_references, "decision must be grounded in policy"
    assert 0.0 <= d.confidence <= 1.0


def test_audit_trail_records_tools():
    state = run_agent(load_claim_from_file(CLAIMS / "claim_01.json"), mode="mock")
    assert any(e["node"] == "tool" for e in state["audit"])
    assert any(e["node"] == "gate" for e in state["audit"])
