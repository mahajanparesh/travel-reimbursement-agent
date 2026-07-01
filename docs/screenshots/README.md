# Screenshots — Streamlit UI (live gpt-5.4 runs)

Demo evidence captured from the Streamlit UI running in **live mode**
(`LLM_MODE=live`, `azure:gpt-5.4`, `reasoning_effort=medium`). Save the five PNGs
here with exactly these filenames (they are embedded in [`../DEMO.md`](../DEMO.md)):

| File | Claim | Decision (as shown) |
|---|---|---|
| `claim_01_approve.png` | TRV-2026-001 | **Approve** — ₹6,800 approved, 98% confidence, auto-approvable |
| `claim_02_partially_approve.png` | TRV-2026-002 | **Partially Approve** — ₹35,700 approved / ₹6,000 deducted (lodging over Tier‑1 cap, TP‑4) |
| `claim_03_reject.png` | TRV-2026-003 | **Reject** — ₹0 approved / ₹7,800 rejected (entertainment + alcohol excluded, TP‑2) |
| `claim_04_manual_review_missing_receipt.png` | TRV-2026-004 | **Manual Review** — missing lodging receipt (₹11,000), TP‑7 |
| `claim_05_manual_review_duplicate.png` | TRV-2026-005 | **Manual Review** — suspected duplicate + date conflict; `VALIDATION_ADJUSTED` (engine reconciled the LLM draft) |

> These are real gpt-5.4 outputs: note the LLM-authored reason codes and
> explanations, and on claim_05 the deterministic validator overriding/reconciling
> the model's draft (the "[Model draft adjusted: …]" note).
