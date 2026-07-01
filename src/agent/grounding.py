"""Policy grounding: retrieve the policy sections relevant to a claim.

POC default is keyword/section retrieval (dependency-light, offline). This runs
*before* the agent reasons, so the model always has policy context to cite.
A semantic-embeddings variant is noted in the design as an optional upgrade.
"""

from __future__ import annotations

from agent.data_store import get_policy_sections, lookup_sections
from agent.models import Claim

# Sections that are always relevant regardless of the claim's contents.
_ALWAYS = ["TP-2", "TP-7", "TP-8"]


def retrieve_policy(claim: Claim) -> list[dict]:
    """Return de-duplicated policy sections relevant to this claim's categories."""
    ordered: list[str] = []

    def add(sid: str):
        if sid and sid not in ordered:
            ordered.append(sid)

    for li in claim.line_items:
        for sec in lookup_sections(li.category):
            add(sec["id"])
    for sid in _ALWAYS:
        add(sid)

    sections = get_policy_sections()
    return [sections[i] for i in ordered if i in sections]
