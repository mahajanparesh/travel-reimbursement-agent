"""Centralised loading of mock data: rules, narrative policy, and claim history.

Everything is read once from files under the project root and cached. Keeping IO
in one place makes the tools and engine pure functions of their inputs.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parents[2]  # .../travel-reimbursement-agent
CONFIG_PATH = BASE_DIR / "config" / "rules.yaml"
POLICY_PATH = BASE_DIR / "policy" / "travel_policy.md"
HISTORY_PATH = BASE_DIR / "data" / "claim_history.json"

# Keyword -> policy section id, used by lookup_policy / grounding.
_TOPIC_MAP = {
    "lodging": "TP-4", "hotel": "TP-4", "stay": "TP-4", "room": "TP-4",
    "meal": "TP-5", "per diem": "TP-5", "food": "TP-5", "diem": "TP-5",
    "air": "TP-3", "flight": "TP-3", "fare": "TP-3", "cabin": "TP-3",
    "transport": "TP-6", "taxi": "TP-6", "cab": "TP-6", "ride": "TP-6", "local": "TP-6",
    "eligib": "TP-2", "exclud": "TP-2", "alcohol": "TP-2", "entertain": "TP-2",
    "minibar": "TP-2", "personal": "TP-2", "category": "TP-2", "fine": "TP-2", "laundry": "TP-2",
    "misc": "TP-2",
    "receipt": "TP-7", "document": "TP-7",
    "approv": "TP-8", "threshold": "TP-8", "matrix": "TP-8",
    "duplicate": "TP-9",
    "manual": "TP-10", "exception": "TP-10", "conflict": "TP-10",
}


@lru_cache(maxsize=1)
def get_rules() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def get_history() -> list[dict]:
    with open(HISTORY_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh).get("history", [])


@lru_cache(maxsize=1)
def get_policy_sections() -> dict[str, dict]:
    """Parse policy markdown into {id: {id, title, quote}} keyed by section id (TP-n)."""
    text = POLICY_PATH.read_text(encoding="utf-8")
    sections: dict[str, dict] = {}
    cur_id = cur_title = None
    buf: list[str] = []

    def flush():
        if cur_id:
            quote = " ".join(l.strip() for l in buf if l.strip())
            quote = re.sub(r"\s+", " ", quote).strip()
            if len(quote) > 240:
                quote = quote[:237].rstrip() + "…"
            sections[cur_id] = {"id": cur_id, "title": cur_title, "quote": quote}

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            head = line[3:].strip()
            parts = head.split(" ", 1)
            cur_id = parts[0]
            cur_title = parts[1].strip() if len(parts) > 1 else head
            buf = []
        elif line.startswith("# "):
            continue
        else:
            buf.append(line)
    flush()
    return sections


def get_section(section_id: str) -> dict | None:
    return get_policy_sections().get(section_id)


def lookup_sections(topic: str) -> list[dict]:
    """Return policy sections relevant to a free-text topic (keyword match)."""
    topic_l = (topic or "").lower()
    ids: list[str] = []
    for kw, sid in _TOPIC_MAP.items():
        if kw in topic_l and sid not in ids:
            ids.append(sid)
    if not ids:
        ids = ["TP-1"]
    sections = get_policy_sections()
    return [sections[i] for i in ids if i in sections]
