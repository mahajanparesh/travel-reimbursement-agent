"""Command-line entry point for the Travel Reimbursement Approval Agent.

Examples
--------
    python -m agent.run --claim data/claims/claim_02.json --explain
    python -m agent.run --all --save
    python -m agent.run --csv data/claims.csv
    LLM_MODE=mock python -m agent.run --all        # zero-credential run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional
    load_dotenv = None

from agent.audit import summarize_audit
from agent.data_store import BASE_DIR
from agent.intake import load_claim_from_file, load_claims_from_csv
from agent.llm_client import describe_config, is_mock
from agent.models import Claim, Decision
from agent.tools import _check_approval_core

CLAIMS_DIR = BASE_DIR / "data" / "claims"
DEFAULT_OUT = BASE_DIR / "samples" / "outputs"

_COLORS = {
    "Approve": "\033[92m", "Partially Approve": "\033[93m",
    "Reject": "\033[91m", "Manual Review": "\033[95m",
}
_RESET, _BOLD, _DIM = "\033[0m", "\033[1m", "\033[2m"


def _color(text: str, code: str) -> str:
    return f"{code}{text}{_RESET}" if sys.stdout.isatty() else text


def _rupees(x: float) -> str:
    return f"₹{x:,.0f}"


def build_output(claim: Claim, decision: Decision, state: dict) -> dict:
    """Assemble the full, serializable result object (decision + metadata + audit)."""
    approval = _check_approval_core(claim.total_claimed or claim.compute_total())
    return {
        "claim_id": claim.claim_id,
        "employee": claim.employee.model_dump(),
        "trip": claim.trip.model_dump(),
        "currency": claim.currency,
        "total_claimed": claim.total_claimed,
        **decision.model_dump(),
        "approver": approval["approver"],
        "auto_approvable": approval["auto_approvable"],
        "audit": summarize_audit(state),
    }


def print_decision(out: dict, explain: bool = False) -> None:
    d = out["decision"]
    banner = _color(f" {d.upper()} ", _BOLD + _COLORS.get(d, ""))
    print()
    print(_color(f"==== {out['claim_id']} — {out['employee']['name']} "
                 f"({out['employee']['grade']}) ====", _BOLD))
    t = out["trip"]
    print(f"Trip: {t['purpose']}, {t['city']} ({t['city_tier']}), "
          f"{t['start_date']}..{t['end_date']}")
    print(f"Decision: {banner}   confidence {out['confidence']:.2f}")
    print(f"Approved: {_rupees(out['approved_amount'])}   "
          f"Rejected: {_rupees(out['rejected_amount'])}   "
          f"(Total claimed {_rupees(out['total_claimed'])})")
    print(f"Approver: {out['approver']} (auto-approvable: "
          f"{'yes' if out['auto_approvable'] else 'no'})")
    if out["reason_codes"]:
        print(f"Reason codes: {', '.join(out['reason_codes'])}")
    if out["deductions"]:
        print("Deductions:")
        for ded in out["deductions"]:
            print(f"  - {ded['line_item']}  −{_rupees(ded['amount'])}  "
                  f"({ded['reason']}, {ded['policy_ref']})")
    print(f"Missing documents: "
          f"{'; '.join(out['missing_documents']) if out['missing_documents'] else 'none'}")
    refs = ", ".join(r["id"] for r in out["policy_references"]) or "none"
    print(f"Policy references: {refs}")
    print(f"Explanation: {out['explanation']}")

    if explain:
        audit = out["audit"]
        print(_color("  -- audit trail (step by step) --", _DIM))
        print(_color(f"  {audit['n_steps']} steps · {audit['n_tools']} tool calls · "
                     f"{audit['total_ms']} ms", _DIM))
        for s in audit["steps"]:
            print(_color(f"  {s['n']:>2}. {s['icon']} {s['label']}: {s['title']}"
                         f"  (+{s['elapsed_ms']} ms)", _DIM))
            if s["detail"]:
                print(_color(f"        └ {s['detail']}", _DIM))


def _save(out: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{out['claim_id']}_output.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _gather_claims(args) -> list[Claim]:
    if args.csv:
        return load_claims_from_csv(args.csv)
    if args.all:
        return [load_claim_from_file(p) for p in sorted(CLAIMS_DIR.glob("claim_*.json"))]
    if args.claim:
        return [load_claim_from_file(args.claim)]
    raise SystemExit("Nothing to do. Pass --claim PATH, --all, or --csv PATH.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Travel Reimbursement Approval Agent")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--claim", help="path to a single claim JSON file")
    src.add_argument("--all", action="store_true", help="run all sample claims in data/claims")
    src.add_argument("--csv", help="path to a claims CSV (one row per line item)")
    parser.add_argument("--explain", action="store_true", help="print the audit trail")
    parser.add_argument("--json", action="store_true", help="print raw JSON only")
    parser.add_argument("--save", action="store_true", help="save output JSON to samples/outputs")
    parser.add_argument("--out", help="directory to save outputs (implies --save)")
    args = parser.parse_args(argv)

    if load_dotenv is not None:
        load_dotenv(BASE_DIR / ".env")

    # Imported here so a mock-mode run never imports langchain_openai.
    from agent.graph import run_agent

    claims = _gather_claims(args)
    out_dir = Path(args.out) if args.out else DEFAULT_OUT
    save = args.save or bool(args.out) or args.all

    if not args.json:
        print(_color(f"LLM: {describe_config()}"
                     f"{'  [mock mode]' if is_mock() else ''}", _DIM))

    # Build the live model once (reused across claims); fail cleanly if misconfigured.
    chat_model = None
    if not is_mock():
        try:
            from agent.llm_client import get_chat_model
            chat_model = get_chat_model()
        except Exception as exc:  # noqa: BLE001
            print(_color(f"[LLM error] {exc}", _BOLD), file=sys.stderr)
            return 2

    results = []
    for claim in claims:
        state = run_agent(claim, chat_model=chat_model)
        out = build_output(claim, state["decision"], state)
        results.append(out)
        if args.json:
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print_decision(out, explain=args.explain)
        if save:
            path = _save(out, out_dir)
            if not args.json:
                print(_color(f"  saved -> {path.relative_to(BASE_DIR)}", _DIM))

    if not args.json and len(results) > 1:
        counts: dict[str, int] = {}
        for r in results:
            counts[r["decision"]] = counts.get(r["decision"], 0) + 1
        print()
        print(_color("Summary: " + ", ".join(f"{k}={v}" for k, v in counts.items()), _BOLD))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
