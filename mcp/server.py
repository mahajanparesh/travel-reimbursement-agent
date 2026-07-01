"""Optional: expose the agent's tools over the Model Context Protocol (MCP).

This demonstrates the optional "MCP-based tool integration" enhancement: the same
deterministic tools the agent uses locally are published as MCP tools that any MCP
client (Claude Desktop, IDEs, other agents) can call.

Requires FastMCP:  pip install fastmcp
Run:  python mcp/server.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from fastmcp import FastMCP
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "FastMCP is not installed. Install it with `pip install fastmcp` to run the MCP server."
    ) from exc

from agent.intake import load_claim_from_dict
from agent.tools import (
    _check_approval_core,
    _check_limit_core,
    _check_receipts_core,
    _detect_duplicate_core,
    _lookup_policy_core,
    _validate_core,
)

mcp = FastMCP("travel-reimbursement-tools")


@mcp.tool
def lookup_policy(topic: str) -> list:
    """Retrieve relevant travel-policy sections (id/title/quote) for a topic."""
    return _lookup_policy_core(topic)


@mcp.tool
def check_limit(category: str, amount: float, city_tier: str = "tier_3", units: int = 1) -> dict:
    """Per-diem/limit + eligibility check for one expense line."""
    return _check_limit_core(category, amount, city_tier, units)


@mcp.tool
def check_approval_threshold(total_amount: float) -> dict:
    """Required approver + auto-approval for a total claim amount."""
    return _check_approval_core(total_amount)


@mcp.tool
def validate_decision(approved_amount: float, rejected_amount: float,
                      total_claimed: float, decision: str) -> dict:
    """Validate a draft decision's label and arithmetic."""
    return _validate_core(approved_amount, rejected_amount, total_claimed, decision)


@mcp.tool
def check_receipt_completeness(claim: dict) -> dict:
    """Missing-receipt check. Pass the full claim as a JSON object."""
    return _check_receipts_core(load_claim_from_dict(claim))


@mcp.tool
def detect_duplicate(claim: dict) -> dict:
    """Duplicate check against claim history. Pass the full claim as a JSON object."""
    return _detect_duplicate_core(load_claim_from_dict(claim))


if __name__ == "__main__":
    mcp.run()
