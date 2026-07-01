"""Unit tests for the deterministic tools (no LLM, no credentials)."""

import os

os.environ.setdefault("LLM_MODE", "mock")

from agent.data_store import BASE_DIR
from agent.intake import derive_tier, load_claim_from_file
from agent.tools import (
    _check_approval_core,
    _check_limit_core,
    _check_receipts_core,
    _detect_duplicate_core,
    _lookup_policy_core,
    _validate_core,
)

CLAIMS = BASE_DIR / "data" / "claims"


def test_check_limit_within():
    r = _check_limit_core("lodging", 5000, "tier_1", 1)
    assert r["eligible"] and r["within_limit"]
    assert r["allowed"] == 5000 and r["overage"] == 0


def test_check_limit_overage():
    r = _check_limit_core("lodging", 24000, "tier_1", 3)  # cap 6000*3 = 18000
    assert r["allowed"] == 18000 and r["overage"] == 6000 and not r["within_limit"]


def test_check_limit_ineligible():
    r = _check_limit_core("alcohol", 1800, "tier_1", 1)
    assert not r["eligible"] and r["allowed"] == 0 and r["overage"] == 1800


def test_airfare_flat_cap():
    r = _check_limit_core("airfare", 25000, "tier_1", 1)
    assert r["allowed"] == 20000 and r["overage"] == 5000


def test_meals_tier_scaling():
    assert _check_limit_core("meals", 4500, "tier_1", 3)["within_limit"]      # cap 1500*3
    assert not _check_limit_core("meals", 4500, "tier_2", 3)["within_limit"]  # cap 1200*3


def test_receipts_missing():
    claim = load_claim_from_file(CLAIMS / "claim_04.json")
    r = _check_receipts_core(claim)
    assert any(m["line_item_id"] == "li2" for m in r["missing"])
    assert not r["all_present"]


def test_receipts_complete():
    claim = load_claim_from_file(CLAIMS / "claim_01.json")
    assert _check_receipts_core(claim)["all_present"]


def test_duplicate_detected():
    claim = load_claim_from_file(CLAIMS / "claim_05.json")
    r = _detect_duplicate_core(claim)
    assert r["is_duplicate"]
    assert any(m["matched_claim_id"] == "TRV-2026-000" for m in r["matches"])


def test_no_duplicate_clean():
    claim = load_claim_from_file(CLAIMS / "claim_02.json")
    assert not _detect_duplicate_core(claim)["is_duplicate"]


def test_approval_bands():
    assert _check_approval_core(6800)["approver"] == "auto"
    assert _check_approval_core(6800)["auto_approvable"] is True
    assert _check_approval_core(41700)["approver"] == "manager"
    assert _check_approval_core(150000)["approver"] == "finance_head"
    assert _check_approval_core(500000)["approver"] == "cfo"


def test_validate_balance():
    assert _validate_core(35700, 6000, 41700, "Partially Approve")["valid"]
    assert not _validate_core(100, 0, 41700, "Approve")["valid"]
    # Manual Review may carry provisional amounts, so the balance check is skipped.
    assert _validate_core(30800, 0, 30800, "Manual Review")["valid"]


def test_lookup_policy():
    assert any(s["id"] == "TP-4" for s in _lookup_policy_core("lodging"))
    assert any(s["id"] == "TP-2" for s in _lookup_policy_core("alcohol"))


def test_derive_tier():
    assert derive_tier("Mumbai") == "tier_1"
    assert derive_tier("Kochi") == "tier_2"
    assert derive_tier("Goa") == "tier_3"
