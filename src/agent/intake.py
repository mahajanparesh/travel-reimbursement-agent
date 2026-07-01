"""Claim intake: load and normalize claims from JSON, CSV, or a dict/form payload."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from agent.data_store import get_rules
from agent.models import Claim, Employee, LineItem, Trip


def derive_tier(city: str) -> str:
    tiers = get_rules()["city_tiers"]
    city_l = (city or "").strip().lower()
    for tier, cities in tiers.items():
        if any(city_l == c.lower() for c in cities):
            return tier
    return "tier_3"


def normalize(claim: Claim) -> Claim:
    """Fill derived fields: city tier and total. Idempotent."""
    if not claim.trip.city_tier:
        claim.trip.city_tier = derive_tier(claim.trip.city)
    if claim.total_claimed is None:
        claim.total_claimed = claim.compute_total()
    return claim


def load_claim_from_dict(data: dict) -> Claim:
    return normalize(Claim(**data))


def load_claim_from_file(path: str | Path) -> Claim:
    with open(path, "r", encoding="utf-8") as fh:
        return load_claim_from_dict(json.load(fh))


def _to_number(value, cast=float):
    value = (value or "").strip()
    if value == "":
        return None
    return cast(float(value)) if cast is int else cast(value)


def load_claims_from_csv(path: str | Path) -> list[Claim]:
    """Load claims from a flat CSV (one row per line item).

    Expected columns: claim_id, employee_id, employee_name, grade, purpose, city,
    start_date, end_date, li_id, category, description, vendor, date, amount,
    nights, days, cabin, receipt. Rows are grouped by claim_id.
    """
    grouped: dict[str, dict] = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = row["claim_id"].strip()
            claim = grouped.setdefault(cid, {
                "claim_id": cid,
                "employee": Employee(
                    id=row.get("employee_id", "").strip(),
                    name=row.get("employee_name", "").strip(),
                    grade=row.get("grade", "L1").strip() or "L1"),
                "trip": Trip(
                    purpose=row.get("purpose", "").strip(),
                    city=row.get("city", "").strip(),
                    start_date=row.get("start_date", "").strip(),
                    end_date=row.get("end_date", "").strip()),
                "line_items": [],
            })
            receipt_raw = (row.get("receipt", "true") or "true").strip().lower()
            claim["line_items"].append(LineItem(
                id=row.get("li_id", f"li{len(claim['line_items']) + 1}").strip(),
                category=row.get("category", "").strip(),
                description=row.get("description", "").strip(),
                vendor=row.get("vendor", "").strip(),
                date=row.get("date", "").strip(),
                amount=float(row["amount"]),
                nights=_to_number(row.get("nights"), int),
                days=_to_number(row.get("days"), int),
                cabin=(row.get("cabin") or "").strip() or None,
                receipt=receipt_raw not in ("false", "0", "no", "missing", ""),
            ))
    return [normalize(Claim(**c)) for c in grouped.values()]
