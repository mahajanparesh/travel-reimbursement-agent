# Travel Reimbursement Approval Agent (POC)

A working prototype of an AI-assisted agent that reviews an employee **travel
reimbursement claim** against policy, limits, receipts, and approval rules, and
returns a **structured recommendation**:

> **Approve · Partially Approve · Reject · Manual Review**

Built with **LangGraph** (agent orchestration) + **Azure OpenAI** (reasoning),
with a **CLI** and a **Streamlit UI**. It runs out-of-the-box with **zero
credentials** in a deterministic *mock mode*, and against a real model for the
live demo.

> This is an interview POC — deliberately lightweight, not a production system.
> Full design rationale: [`docs/DESIGN.md`](docs/DESIGN.md) · Demo walkthrough & evidence: [`docs/DEMO.md`](docs/DEMO.md).

---

## The core idea: deterministic tools + LLM judgement

The single most important design decision: **all money math and rule checks live
in plain Python tools** (never hallucinated), while the **LLM orchestrates** —
deciding which tools to call, combining their results, handling ambiguity, and
explaining the outcome. A deterministic **validator + manual-review gate** wraps
the agent so uncertain/incomplete/conflicting claims are routed to **Manual
Review** instead of being forced.

```mermaid
flowchart LR
  S((start)) --> intake --> ground --> agent
  agent -->|has tool_calls| tools
  tools --> agent
  agent -->|no tool_calls| finalize
  finalize --> validate --> gate
  gate -->|checks pass| E((end))
  gate -->|uncertain / incomplete / conflict| manual["force Manual Review<br/>+ reason codes"] --> E
```

| Node | Does |
|---|---|
| **intake** | Load + normalize a claim (JSON/CSV/dict); derive city tier + total |
| **ground** | Retrieve relevant policy sections *before* deciding (context grounding) |
| **agent ⇄ tools** | LLM decides which of 6 tools to call; tool node executes them (ReAct loop) |
| **finalize** | Produce the structured `Decision` (LLM structured output, or the engine in mock mode) |
| **validate** | Reconcile the LLM draft against the deterministic engine (the source of truth) |
| **gate** | Apply the confidence threshold; force Manual Review + reason codes when needed |

---

## Quickstart (zero credentials)

```bash
cd travel-reimbursement-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                     # makes `agent` importable + adds the `travel-agent` CLI

# Run all 5 sample claims (mock mode is the default — no API key needed)
python -m agent.run --all
```

You'll see one of the four decisions per claim, with approved/rejected amounts,
deductions, missing documents, policy citations, confidence, and reason codes.

Run one claim with the full **audit trail**:

```bash
python -m agent.run --claim data/claims/claim_02.json --explain
```

Launch the **web UI**:

```bash
pip install streamlit
streamlit run ui/streamlit_app.py
```

Run the **tests / evaluation**:

```bash
pytest -q
```

---

## Using a real LLM (Azure OpenAI) for the live demo

Copy `.env.example` to `.env` and set:

```env
LLM_MODE=live
LLM_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_API_VERSION=2025-03-01-preview
AZURE_OPENAI_DEPLOYMENT=gpt-5.4
AZURE_OPENAI_REASONING_EFFORT=medium   # gpt-5.x reasoning: minimal | low | medium | high
```

Then `python -m agent.run --all` uses the real model. The agent calls tools,
combines results, and produces structured output; the deterministic validator
still backs it up for correctness.

> **Reasoning models (gpt-5.x / o-series):** set `AZURE_OPENAI_REASONING_EFFORT`
> to control depth (`minimal`→fastest/cheapest, `high`→most thorough). The client
> automatically **omits `temperature`** for these models (they reject it); set the
> effort to `none` to run gpt-5.x as a standard model with temperature instead.

**Other providers (no Azure key):** set `LLM_PROVIDER=local` and point
`LLM_BASE_URL` at an OpenAI-compatible endpoint (e.g. Ollama
`http://localhost:11434/v1`). The same agent code runs unchanged.

| Mode | Env | Needs a key? | Use |
|---|---|---|---|
| **mock** (default) | `LLM_MODE=mock` | No | Zero-setup demo + reproducible tests |
| **azure** | `LLM_MODE=live` `LLM_PROVIDER=azure` | Yes | Live interview demo |
| **local** | `LLM_MODE=live` `LLM_PROVIDER=local` | No | Offline OSS model (Ollama) |

---

## The six tools

| Tool | Purpose |
|---|---|
| `lookup_policy` | Retrieve policy sections (with citable IDs) for grounding |
| `check_limit` | Per-diem/limit + eligibility for one line item (computes overage) |
| `check_receipt_completeness` | Which required receipts are missing |
| `detect_duplicate` | Flag line items matching a past claim (vendor+date+amount) |
| `check_approval_threshold` | Required approver / auto-approval per the matrix |
| `validate_decision` | Sanity-check a draft's label + arithmetic |

The same tools are also exposed over **MCP** (optional enhancement):
`pip install fastmcp && python mcp/server.py`.

---

## Sample claims (cover all four outcomes)

| Claim | Scenario | Decision |
|---|---|---|
| `claim_01` | Clean trip, within limits, receipts attached | **Approve** |
| `claim_02` | Hotel over the nightly cap | **Partially Approve** (−₹6,000) |
| `claim_03` | Excluded categories (entertainment, alcohol) | **Reject** |
| `claim_04` | Missing receipt on a material item | **Manual Review** (`RECEIPT_MISSING`) |
| `claim_05` | Duplicate of a prior claim + date conflict | **Manual Review** (`POSSIBLE_DUPLICATE`, `POLICY_CONFLICT`) |

Generated decision JSONs live in [`samples/outputs/`](samples/outputs/).

### Structured output (example — `claim_02`)

```json
{
  "claim_id": "TRV-2026-002",
  "decision": "Partially Approve",
  "approved_amount": 35700.0,
  "rejected_amount": 6000.0,
  "deductions": [
    { "line_item": "Hotel - 3 nights", "amount": 6000.0,
      "reason": "Exceeds cap (6000/night × 3 (tier_1) per night basis)", "policy_ref": "TP-4" }
  ],
  "missing_documents": [],
  "policy_references": [ { "id": "TP-4", "title": "Lodging Limits", "quote": "…" } ],
  "confidence": 0.9,
  "explanation": "Approved ₹35,700; deducted ₹6,000 … Requires manager approval.",
  "reason_codes": ["LIMIT_EXCEEDED"],
  "approver": "manager",
  "audit": { "node_timeline": ["intake","ground","agent","tool", "…","gate"], "tools_called": [ … ] }
}
```

---

## Manual-review routing (reason codes)

| Trigger | Reason code |
|---|---|
| Confidence below threshold (default `0.60`) | `LOW_CONFIDENCE` |
| Missing receipt on a material item | `RECEIPT_MISSING` |
| Suspected duplicate | `POSSIBLE_DUPLICATE` |
| Expense date outside the trip window / conflict | `POLICY_CONFLICT` |
| LLM draft corrected by the validator | `VALIDATION_ADJUSTED` |

---

## Project layout

```
travel-reimbursement-agent/
├── config/rules.yaml            # limits · approval matrix · eligibility
├── policy/travel_policy.md      # narrative policy (citable section IDs)
├── data/
│   ├── claims/claim_01..05.json # sample claims (all 4 outcomes)
│   ├── claims.csv               # CSV intake demo
│   ├── receipts/receipts.json   # receipt metadata
│   └── claim_history.json       # duplicate-detection corpus
├── src/agent/
│   ├── models.py                # Pydantic contracts (Claim, Decision)
│   ├── data_store.py            # loads rules/policy/history
│   ├── intake.py                # JSON/CSV/dict loaders + normalization
│   ├── grounding.py             # policy retrieval (keyword)
│   ├── tools.py                 # 6 tools (core logic + @tool wrappers)
│   ├── engine.py                # deterministic decision engine (source of truth)
│   ├── llm_client.py            # provider-agnostic model factory (azure/openai/local/mock)
│   ├── graph.py                 # the LangGraph state machine
│   ├── validator.py             # reconcile draft vs engine + manual-review gate
│   ├── audit.py                 # audit-trail helpers
│   └── run.py                   # CLI
├── ui/streamlit_app.py          # web UI
├── mcp/server.py                # optional MCP tool server (FastMCP)
├── tests/                       # unit tests + scenario eval
└── samples/outputs/             # saved decision JSONs
```

---

## Design choices & trade-offs

- **LangGraph over a hand-rolled loop** — makes *workflow control* explicit and the
  audit trail natural; kept small (~6 nodes).
- **Deterministic tools + LLM** — correctness (no hallucinated math) *and* genuine
  agentic behaviour. The engine is the source of truth; the LLM adds reasoning,
  tool-use, and natural-language explanation.
- **Validator reconciliation** — if the LLM's draft disagrees with the engine, the
  authoritative result wins and the discrepancy is logged (`VALIDATION_ADJUSTED`).
  When they agree, the richer LLM output is kept.
- **Mock mode** — the whole pipeline runs deterministically with no credentials, so
  anyone can run it and the tests are reproducible in CI. This replaced a hosted
  LLM proxy (dropped as over-engineering for a POC).
- **Keyword policy retrieval** — dependency-light and offline; a semantic-embeddings
  variant is an easy upgrade.

## Assumptions & limitations

- **Mock data only** — fictional policy/claims/receipts; no real ERP/HR integration.
- **Single currency (INR)**; no FX. **Receipt *metadata* only** — no image OCR.
- **No persistence/auth/RBAC**; claim history is a static JSON file.
- **Confidence** is a model/heuristic value, not statistically calibrated.
- **Approver level** is informational metadata; it does not by itself force Manual Review.

## What I'd do next (towards production)

- Replace mock/BYO-key with a secured **LLM gateway** (server-side key, locked
  deployment, budget caps) so callers never see the secret.
- Receipt **OCR + fraud signals**; **semantic RAG** over a full policy corpus;
  multi-currency.
- **Persistence** (Postgres checkpointer), a human-in-the-loop review queue, RBAC,
  observability (LangSmith), and an eval harness with labelled claims + accuracy metrics.

---

## Requirements coverage (assignment)

| Requirement | Where |
|---|---|
| Claim intake (JSON/CSV/form/API) | `intake.py`; CLI `--claim`/`--all`/`--csv`; Streamlit |
| Context grounding before deciding | `ground` node + `lookup_policy` |
| ≥ 2 meaningful tools | 6 tools (`tools.py`) |
| LLM decides tool use + combines results | `graph.py` ReAct loop (bind_tools) |
| Handle missing/conflicting info | receipts/duplicate tools + validator + gate |
| Structured output (all 7 fields) | `Decision` model (`models.py`) |
| Manual-review routing | `gate` + reason codes |
| Policy + limit/matrix + eligibility files | `policy/`, `config/rules.yaml` |
| 3–5 claims (all 4 outcomes) | `data/claims/` |
| Mock receipts | `data/receipts/` |
| README + sample outputs + assumptions | this file + `samples/outputs/` |
| Audit trail | `audit.py` + `--explain` + UI panel |
| Test/eval script | `tests/` |
| Confidence / reason codes | `Decision.confidence` + `reason_codes` |
| MCP tool integration | `mcp/server.py` |
```
