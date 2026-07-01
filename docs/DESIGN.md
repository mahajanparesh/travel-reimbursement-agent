# Travel Reimbursement Approval Agent — Solution Design (POC)

> **Companion to:** `AssignmentUnderstanding/Assignment_Understanding.md`
> **Source assignment:** `ProblemStatement/GenAI_Developer_Candidate_Assignment_Travel_Reimbursement.pdf`
> **Role:** GenAI Developer (HCLTech)
> **Nature of this document:** The proposed solution — architecture, components, workflow, data, and build plan — for a **runnable prototype (POC)**. Deliberately *not* production-grade. Every design choice is traced back to an assignment requirement or scoring axis.

---

## 0. How to read this document

This is the **design/blueprint**, not the code. It is detailed enough to (a) drive the build and (b) demonstrate HCLTech-level design judgement on its own. Section **15 (Requirements Traceability)** proves coverage of every Must / Input / Deliverable / Enhancement item from the understanding doc.

**Confirmed decisions (from our discussion):**

| Decision | Choice | Why |
|---|---|---|
| Language | **Python** | GenAI ecosystem, Azure OpenAI + LangGraph first-class, role fit. |
| Orchestration | **LangGraph (LangChain 1.x)** | Makes *workflow control* (a scoring axis) explicit and demonstrable; checkpointer gives the audit trail almost for free. |
| Interface | **CLI + small Streamlit UI** | CLI = scriptable demo + tests; Streamlit = strong live-interview demo. |
| LLM provider | **Azure OpenAI** (behind a provider-agnostic wrapper) | Available subscription; swappable to local/OSS or a deterministic mock. |
| LLM access for evaluators | **Bring-your-own-key + local fallback + zero-setup mock mode** (no hosted proxy) | Secure, runnable-by-anyone, no ops overhead. Proxy kept as a documented *production* option. |

---

## 1. Solution at a glance

A **single-agent, tool-calling system** built as a small **LangGraph state machine**. The LLM (Azure OpenAI) is the *reasoning brain* that decides which tools to call, combines their results, and handles ambiguity. A set of **deterministic Python tools** (limit math, receipt checks, duplicate detection, approval matrix, policy lookup) does the *exact, auditable work*. A **deterministic validator + manual-review gate** wraps the agent so uncertain/incomplete/conflicting cases are routed to **Manual Review** instead of being forced.

**The core design insight:** *deterministic tools for correctness, LLM for orchestration + judgement + explanation.* The money math and rule checks are never hallucinated — they come from code — while the LLM provides the agentic behavior (deciding *when* to use which tool, reconciling conflicts) and the natural-language rationale. This is what simultaneously satisfies **business correctness** and **reliability**.

```
Claim ─▶ Intake ─▶ Policy Grounding ─▶ [ LLM Agent ⇄ Tools ] ─▶ Finalize(structured) ─▶ Validate ─▶ Manual-Review Gate ─▶ Decision JSON + Audit Trail
```

Output is one of **Approve / Partially Approve / Reject / Manual Review**, as a strict-schema JSON object containing all seven required fields.

---

## 2. Design principles (POC framing, tied to scoring)

| Principle | What it means here | Scoring axis it serves |
|---|---|---|
| **Reliability over cleverness** | Deterministic math + strict schema + explicit fallbacks; never force a shaky decision. | Reliability |
| **Grounded, not guessed** | Every decision cites policy clauses and rule IDs the tools returned. | Business correctness |
| **Visible agency** | The LLM genuinely *chooses* tools; the graph + audit trail make that visible. | Practical GenAI/Agentic AI |
| **Small and legible** | A handful of small nodes/tools; no feature sprawl; mock data only. | Developer judgement |
| **Runnable by anyone** | Mock mode runs the whole pipeline with zero credentials. | Hands-on implementation quality |
| **Honest about scope** | Clear assumptions/limitations; production concerns named, not faked. | Developer judgement |

**Explicit non-goals (POC boundaries):** no real ERP/HR/finance integration, no auth/RBAC, no database, no OCR of receipt *images* (we use receipt *metadata*), no multi-currency/FX, no horizontal scaling, no hosted secret proxy.

---

## 3. Key design decisions & rationale

### 3.1 Why LangGraph (and how we keep it simple)
LangGraph models the agent as an explicit **graph of nodes over a shared state**. We use it because the assignment scores *"workflow control"* directly, and a graph makes the control flow inspectable and demo-able. We keep it **small** — ~6 nodes, each a short function — and we wrap the LLM's ReAct-style loop with **deterministic guardrail nodes** (validate, gate) that a pure prompt could not guarantee.
- **API currency:** use **`create_agent`** (LangChain 1.x) for the model⇄tools core if we want minimal code; `langgraph.prebuilt.create_react_agent` is now deprecated. Our design uses a **thin custom `StateGraph`** so the validator and manual-review gate are first-class nodes — but the agent core can be the prebuilt `create_agent` to cut code. ([LangChain reference](https://reference.langchain.com/python/langgraph.prebuilt/chat_agent_executor/create_react_agent))
- **Audit trail for free:** attach a checkpointer (`MemorySaver` in dev) and stream with `stream_mode="updates"`; checkpoints capture every node, tool call, and intermediate result → satisfies the *audit trail* enhancement with little extra code.

### 3.2 Why deterministic tools + LLM (hybrid), not LLM-only
An LLM-only approach can mis-add numbers or invent limits. By putting all arithmetic and rule lookups in **plain Python tools**, decisions are **reproducible and correct**, and the LLM is freed to do what it's good at: deciding which checks matter, reconciling conflicts, and explaining. This hybrid is the single most important reliability decision.

### 3.3 Why CLI + Streamlit
- **CLI** (`run.py`): batch-run sample claims, feed JSON/CSV, emit JSON — ideal for tests and reproducible evidence.
- **Streamlit**: paste/upload a claim or fill a form; see a color-coded decision card, the deductions, missing docs, **clickable policy citations**, a confidence gauge, and an expandable **audit trail**. This is the live-interview "wow" surface and covers the optional *simple UI* enhancement.

### 3.4 LLM access strategy (my recommendation, with rationale)
The key must never live in shared code, yet evaluators should be able to run it. We support **four modes behind one thin wrapper**, selected by env var:

| Mode | For whom | How |
|---|---|---|
| **Azure** (default) | You (live demo); evaluators with a key | `AZURE_OPENAI_*` env vars |
| **OpenAI-compatible** | Evaluators with any OpenAI key | `LLM_BASE_URL` + `LLM_API_KEY` |
| **Local** | Offline evaluators | Ollama (`http://localhost:11434/v1`), a tool-calling-capable model |
| **Mock** (`LLM_MODE=mock`) | Anyone, zero setup | A **deterministic stand-in chat model** plugged into the *same* graph — runs the full pipeline and emits valid structured output **with no credentials** |

**Why not the hosted Azure Functions proxy** (from the earlier builder note): it's real ops + security + teardown burden (secret storage, rate limiting, budget caps, disabling after the window) — precisely the over-engineering the assignment warns against. **Mock mode** already guarantees "runnable by anyone," and the **live demo** uses your real Azure key. The proxy is documented in §19 as the path I'd take *for production*, which demonstrates I considered it without paying its cost in the POC.

---

## 4. High-level architecture

```mermaid
flowchart TB
  subgraph IN[Inputs - mock data only]
    C["Claim<br/>JSON / CSV / form"]
    P["travel_policy.md<br/>(narrative, section IDs)"]
    R["rules.yaml<br/>limits · approval matrix · eligibility"]
    H["claim_history.json<br/>(for duplicate detection)"]
  end

  subgraph APP["LangGraph Agent Application (Python)"]
    direction TB
    I["Intake & Normalize<br/>(Pydantic Claim)"]
    G["Policy Grounding<br/>(retrieve relevant clauses)"]
    AG["LLM Agent Node<br/>(Azure OpenAI · decides tool use)"]
    TL["Tool Node<br/>(6 deterministic tools)"]
    FN["Finalize<br/>(strict structured output)"]
    VL["Validator<br/>(math · schema · rule consistency)"]
    MG["Manual-Review Gate<br/>(reason codes)"]
  end

  O["Structured Decision (JSON)<br/>+ Audit Trail"]

  C --> I --> G --> AG
  AG <--> TL
  AG --> FN --> VL --> MG --> O
  P --> G
  R --> TL
  H --> TL
  G -. grounds .-> AG
```

**Layered view:**
- **Data layer** — mock policy (narrative), `rules.yaml` (structured limits/matrix/eligibility), sample claims, receipt metadata, claim history.
- **Tool layer** — six deterministic functions; the only place money math and rule checks happen.
- **Reasoning layer** — LangGraph state machine; LLM agent core + deterministic guardrail nodes.
- **Contract layer** — Pydantic models + strict JSON schema for the decision.
- **Interface layer** — CLI and Streamlit, both calling the same graph.

---

## 5. The agent as a LangGraph state machine

### 5.1 Graph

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

### 5.2 Shared state (TypedDict)

```python
class AgentState(TypedDict):
    claim: Claim                                  # normalized input
    policy_context: list[PolicySnippet]           # retrieved clauses (grounding)
    messages: Annotated[list, add_messages]       # the tool-calling conversation
    tool_results: dict                            # accumulated structured tool outputs
    draft_decision: Decision | None               # LLM's structured proposal
    decision: Decision | None                     # final, post-gate
    audit: list[AuditEvent]                       # appended by every node
```

### 5.3 Node-by-node

| Node | LLM? | Responsibility |
|---|---|---|
| **intake** | No | Load + normalize the claim (JSON/CSV/form) into a `Claim`; basic field validation. |
| **ground** | No | Retrieve policy clauses relevant to the claim's categories; load applicable rule rows. Populates `policy_context` *before* any decision (satisfies "context grounding"). |
| **agent** | Yes | Azure OpenAI with bound tools + system prompt (role, policy summary, decision rubric, output contract). Emits tool calls or, when done, hands off to finalize. This is the agentic core. |
| **tools** | No | `ToolNode` executes the requested tool(s), appends results to `tool_results` and the message log, loops back to **agent**. |
| **finalize** | Yes | Produce the **strict structured** `Decision` (json_schema, `strict:true`) from the gathered evidence. |
| **validate** | No | Deterministic checks: arithmetic identity (`approved + rejected == claimed` within tolerance), schema completeness, citations present, rule consistency. |
| **gate** | No | Manual-review routing (see §10). Can override any decision to **Manual Review** with reason codes. |

The two conditional edges — **agent→tools vs agent→finalize**, and **gate→end vs gate→manual** — are the explicit "workflow control" the rubric rewards.

---

## 6. Agentic workflow: deciding, combining, handling ambiguity

This section maps directly to the Must-have *"Show how the LLM decides when to use tools, combines results, and handles missing or conflicting information."*

- **Deciding when to use tools** — Tools are *bound* to the model (not called in a fixed script). The system prompt describes each tool and *when* it's relevant; the model issues tool calls itself. Example: a hotel line item triggers `check_limit`; a high total triggers `check_approval_threshold`; a same-vendor/date pattern triggers `detect_duplicate`.
- **Combining results** — Tool outputs accumulate in `tool_results` and the message log; the model reasons over the *set* (e.g., "limit exceeded by ₹2,000 **and** receipt present **and** under approval ceiling" → *Partially Approve* with a ₹2,000 deduction).
- **Missing information** — `check_receipt_completeness` returns which mandatory receipts are absent. Missing receipt on a **material** item → cannot verify → **Manual Review** (or targeted deduction if policy allows), never a silent approval.
- **Conflicting information** — e.g., category says "Meals" but vendor/amount looks like alcohol (policy-excluded), or claim date precedes the trip. The validator flags the conflict; the gate routes to **Manual Review** with a reason code. The LLM is *prompted to surface conflicts rather than resolve them silently.*
- **Reliability guardrails** — Even if the LLM proposes "Approve," the deterministic validator can downgrade to **Manual Review** when math/citations/thresholds don't hold. The human-trusted path is code, not prose.

---

## 7. Tool catalog

Six deterministic tools (assignment requires ≥2; these map onto the examples it lists). Each is a `@tool`-decorated Python function with a typed signature and a small, JSON-serializable return.

| # | Tool | Purpose | Key inputs → output | Maps to |
|---|---|---|---|---|
| 1 | **`lookup_policy`** | Retrieve relevant policy clauses for grounding + citations | `query`/`category` → `[{id, title, quote}]` | Context grounding; `policy_references` |
| 2 | **`check_limit`** | Per-diem / category cap math; computes overage | `category, amount, nights, city_tier` → `{limit, claimed, allowed, overage}` | Partial-approve deductions |
| 3 | **`check_receipt_completeness`** | Which items require receipts and which are missing | `claim` → `{required[], present[], missing[]}` | `missing_documents`; Manual Review |
| 4 | **`detect_duplicate`** | Flag likely duplicate vs. claim history | `claim, history` → `{is_duplicate, matches[]}` | Reject / Manual Review |
| 5 | **`check_approval_threshold`** | Approval-matrix lookup (auto-approve ceiling / required approver) | `amount, employee_role` → `{auto_approvable, approver_level}` | Manual Review routing |
| 6 | **`validate_decision`** | Output validator: schema + arithmetic + rule-consistency | `draft_decision` → `{valid, issues[]}` | Reliability; structured output |

**Why six, not two:** each maps to a distinct, named decision factor in the assignment and to a real sample-claim outcome. They stay small and single-purpose, so this is *coverage*, not over-engineering. If trimming for time, tools 1–4 are the minimum that still produces all four decision types; 5–6 are reliability boosters.

---

## 8. Policy grounding & retrieval

Grounding is split into **structured rules** and a **narrative policy**, because the two answer different questions.

- **Structured rules** — `config/rules.yaml`: per-category limits (e.g., hotel/night by city tier, meal per-diem, flight class by grade), the **approval matrix** (amount band → approver / auto-approve ceiling), and **category eligibility** (allowed vs excluded categories). Consumed deterministically by `check_limit` and `check_approval_threshold`. This is where the *numbers* live.
- **Narrative policy** — `policy/travel_policy.md`: human-readable policy with stable **section IDs** (e.g., `TP-4.2 Lodging`). `lookup_policy` retrieves the relevant sections and returns `{id, title, quote}` so the decision can **cite** them in `policy_references`.

**Retrieval method (POC default): keyword/section match — no vector DB.** It's dependency-light, offline-friendly, and fully sufficient for a short curated policy. **Optional upgrade path:** embed sections with `text-embedding-3-small` for semantic retrieval — wired behind a flag so the default stays simple. This keeps grounding real and citable without standing up infrastructure.

---

## 9. Structured output contract

Enforced via **Azure OpenAI structured outputs** (`response_format: {type: "json_schema", strict: true}`) and a Pydantic model. Strict schema rules: every field required, `additionalProperties:false`, and when combining strict tools with structured output, `parallel_tool_calls=false`. ([Microsoft Learn — Structured outputs](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/structured-outputs))

```json
{
  "decision": "Approve | Partially Approve | Reject | Manual Review",
  "approved_amount": 0,
  "rejected_amount": 0,
  "deductions": [
    { "line_item": "Hotel (2 nights)", "amount": 2000, "reason": "Exceeds ₹6,000/night tier-1 cap", "policy_ref": "TP-4.2" }
  ],
  "missing_documents": ["Receipt for airport taxi (₹1,200)"],
  "policy_references": [
    { "id": "TP-4.2", "title": "Lodging limits", "quote": "Hotel reimbursement capped at ₹6,000/night for Tier-1 cities." }
  ],
  "confidence": 0.0,
  "explanation": "Short, human-readable rationale tying the numbers to the cited rules.",
  "reason_codes": ["LIMIT_EXCEEDED", "RECEIPT_MISSING"],
  "audit": { "tools_called": [], "context_retrieved": [], "intermediate": [] }
}
```

**Required-field coverage:** `decision` ✓, `approved_amount` ✓, `deductions`/`rejected_amount` ✓, `missing_documents` ✓, `policy_references` ✓, `confidence` ✓, `explanation` ✓. `reason_codes` and `audit` are the optional-enhancement extras (confidence/reason codes + audit trail).

---

## 10. Manual-review routing & reason codes

The gate (and the LLM, via prompt) route to **Manual Review** rather than forcing a decision when any of these hold:

| Trigger | Reason code |
|---|---|
| Model confidence below threshold (default `0.60`) | `LOW_CONFIDENCE` |
| Mandatory receipt missing on a material item | `RECEIPT_MISSING` |
| Possible duplicate detected | `POSSIBLE_DUPLICATE` |
| Amount above auto-approval ceiling (needs approver) | `ABOVE_THRESHOLD` |
| Policy conflict / category mismatch / date anomaly | `POLICY_CONFLICT` |
| Category not in eligibility list (genuine exception) | `POLICY_EXCEPTION` |
| Validator arithmetic/schema failure | `VALIDATION_FAILED` |

Reason codes are machine-readable (drive routing/queues) and human-readable (shown in UI). This doubles as the *"confidence score or reason codes for manual review"* enhancement.

---

## 11. Sample data plan (covers all four outcomes)

A short **travel policy** (Markdown) + **rules.yaml** (limit table + approval matrix + eligibility) + **5 claims** spanning every decision type + **receipt metadata** + a small **claim history** for duplicate detection.

| Claim | Scenario | Expected decision | Exercises |
|---|---|---|---|
| `claim_01` | Clean economy trip, all receipts, under ceiling | **Approve** | happy path, grounding |
| `claim_02` | Hotel over nightly cap, receipt present | **Partially Approve** | `check_limit`, deduction math |
| `claim_03` | Claims an excluded category (e.g., alcohol/minibar) | **Reject** | eligibility, citations |
| `claim_04` | Missing receipt on a high-value item / above approval ceiling | **Manual Review** | `check_receipt_completeness`, `check_approval_threshold` |
| `claim_05` | Duplicate of a prior claim / conflicting dates | **Manual Review** | `detect_duplicate`, conflict handling |

Receipt metadata fields: `date, amount, category, vendor, attachment_status`. Currency fixed to **INR** for the POC (FX out of scope). All data is fictional — **no real employee/company data**.

---

## 12. LLM access, configuration & provider-swap

A thin `llm_client` factory returns a LangChain chat model based on env vars, so the graph is provider-agnostic.

```env
# .env.example
LLM_PROVIDER=azure            # azure | openai | local | mock
LLM_MODE=live                 # live | mock  (mock = deterministic, no creds)

# Azure (live demo + key-holding evaluators)
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=***
AZURE_OPENAI_API_VERSION=2025-03-01-preview
AZURE_OPENAI_DEPLOYMENT=gpt-4.1            # tool-calling + structured-output capable
AZURE_OPENAI_EMBED_DEPLOYMENT=text-embedding-3-small   # optional (semantic retrieval)

# OpenAI-compatible / local (evaluators without Azure)
LLM_BASE_URL=                  # e.g. http://localhost:11434/v1 for Ollama
LLM_API_KEY=
LLM_MODEL=

MANUAL_REVIEW_CONFIDENCE_THRESHOLD=0.60
```

- **Model choice:** default deployment **GPT-4.1** (or `gpt-4o`/`gpt-4.1-mini` for cost) — all support tool calling + structured outputs; kept behind config so it's swappable. ([Azure model catalog](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure))
- **Mock mode** injects a deterministic stand-in chat model into the *same* LangGraph graph, so the entire workflow (tools, validator, gate, structured output) runs and is testable **without any credentials**. This is what makes the repo runnable by every evaluator and powers reproducible tests.

---

## 13. Project structure

```
travel-reimbursement-agent/
├── README.md                      # setup, env vars, run steps, design choices
├── requirements.txt               # pinned at build (langgraph, langchain, langchain-openai, pydantic, streamlit, pyyaml, ...)
├── .env.example
├── config/
│   └── rules.yaml                 # limits · approval matrix · eligibility
├── policy/
│   └── travel_policy.md           # narrative policy with section IDs
├── data/
│   ├── claims/                    # claim_01..05.json
│   ├── claims.csv                 # CSV intake demo
│   ├── receipts/                  # receipt metadata
│   └── claim_history.json         # duplicate-detection corpus
├── src/agent/
│   ├── models.py                  # Pydantic: Claim, Decision, PolicySnippet, AuditEvent
│   ├── intake.py                  # JSON/CSV/form loaders + normalization
│   ├── grounding.py               # policy retrieval (keyword; optional embeddings)
│   ├── tools.py                   # the 6 tools + schemas
│   ├── llm_client.py              # provider-agnostic factory (azure/openai/local/mock)
│   ├── graph.py                   # LangGraph StateGraph (nodes + edges)
│   ├── validator.py               # arithmetic/schema/consistency checks
│   ├── audit.py                   # audit-trail assembly
│   └── run.py                     # CLI entry (--claim / --all / --explain)
├── ui/
│   └── streamlit_app.py           # small web UI
├── mcp/                           # OPTIONAL enhancement
│   └── server.py                  # FastMCP server exposing the same tools
├── tests/
│   ├── test_tools.py              # unit tests for deterministic tools
│   └── test_eval.py               # runs all sample claims, asserts expected decision
└── samples/outputs/               # ≥3 saved decision JSONs (deliverable evidence)
```

---

## 14. Tech stack & dependencies

| Concern | Choice |
|---|---|
| Language / runtime | Python 3.11+ |
| Orchestration | LangGraph + LangChain 1.x (`create_agent` core, custom `StateGraph` wrapper) |
| LLM SDK | `langchain-openai` (`AzureChatOpenAI`); OpenAI-compatible for local/mock |
| Data contracts | Pydantic v2 |
| Config | PyYAML (`rules.yaml`), `python-dotenv` |
| UI | Streamlit |
| Tests | pytest |
| Optional | `fastmcp` (MCP server), `text-embedding-3-small` (semantic retrieval) |

Dependencies are intentionally few. Exact version pins go in `requirements.txt` at build time.

---

## 15. Requirements traceability matrix

Every item from the understanding doc's checklist, mapped to where this design satisfies it.

| # | Requirement | Type | Satisfied by |
|---|---|---|---|
| 1 | Accept claim from JSON/CSV/form/API | Must | `intake.py`; CLI `--claim`/`--all`; Streamlit form; CSV loader |
| 2 | Retrieve/reference policy before deciding | Must | `ground` node + `lookup_policy` (runs before agent) |
| 3 | ≥2 meaningful tools | Must | §7 — six tools |
| 4 | LLM decides tool use, combines results | Must | bound tools + ReAct loop in `graph.py` (§6) |
| 5 | Handle missing/conflicting info | Must | receipt/duplicate tools + validator + gate (§6, §10) |
| 6 | Structured output, all 7 fields | Must | strict json_schema `Decision` (§9) |
| 7 | Manual-Review routing | Must | `gate` node + reason codes (§10) |
| 8 | Travel policy file | Input | `policy/travel_policy.md` |
| 9 | Limit table / approval matrix / eligibility | Input | `config/rules.yaml` |
| 10 | 3–5 claims covering all 4 outcomes | Input | 5 claims (§11) |
| 11 | Mock receipts/metadata | Input | `data/receipts/` |
| 12 | Runnable code + sample data | Deliverable | repo per §13 |
| 13 | README (setup, env, run, design) | Deliverable | `README.md` |
| 14 | ≥3 sample outputs | Deliverable | `samples/outputs/` |
| 15 | Demo evidence | Deliverable | Streamlit screenshots + CLI output + saved JSON |
| 16 | Assumptions & limitations | Deliverable | §19 (ported into README) |
| 17 | UI / chatbot | Enhancement | Streamlit UI |
| 18 | Audit trail | Enhancement | LangGraph checkpointer + `audit` field |
| 19 | Test / eval script | Enhancement | `tests/test_eval.py` |
| 20 | Confidence / reason codes | Enhancement | `confidence` + `reason_codes` (§9, §10) |
| 21 | MCP-based tools | Enhancement | optional `mcp/server.py` (FastMCP) |

**All 7 Musts and all 4 Inputs covered; 5 of 5 optional enhancements have a home** (MCP gated on remaining time).

---

## 16. Build plan (2–3 day timebox)

**Day 1 — skeleton that runs end-to-end (mock mode)**
Data + `rules.yaml` + policy doc → Pydantic models → intake → the six tools (deterministic, unit-tested) → `llm_client` incl. mock → minimal `StateGraph` → CLI on one claim. Goal: one claim flows start→finish in mock mode.

**Day 2 — correctness + reliability**
Structured-output finalize → validator → manual-review gate + reason codes → grounding/citations → all 5 sample claims hit expected decisions on Azure → audit trail → README + saved sample outputs.

**Day 3 — demo polish + enhancements (buffer)**
Streamlit UI → `test_eval.py` → live-demo rehearsal → *(if time)* MCP server, semantic retrieval. Anything here is droppable without harming the core.

> Sequencing reflects the submission guidance: *a small, working, well-explained prototype beats a broad, fragile one.* The core (Days 1–2) is fully functional alone.

---

## 17. Testing & evaluation

- **Unit tests** (`test_tools.py`) — deterministic tools: limit math, receipt completeness, duplicate detection, approval thresholds. No LLM needed.
- **Scenario eval** (`test_eval.py`) — run all five claims through the graph (mock mode for determinism) and assert the expected `decision`. This is the *eval script* enhancement and the regression net.
- **Manual demo** — CLI `--all` for batch evidence; Streamlit for interactive walkthrough.

Because tools and the gate are deterministic, the suite is **stable in CI without credentials**.

---

## 18. Optional enhancements — coverage summary

| Enhancement | Plan |
|---|---|
| Simple UI / chatbot | **In** — Streamlit decision UI |
| Audit trail | **In** — LangGraph checkpointer + `audit` field + Streamlit panel |
| Test/eval script | **In** — `test_eval.py` over all samples |
| Confidence / reason codes | **In** — `confidence` + `reason_codes` |
| MCP-based tools | **Optional/time-permitting** — FastMCP server exposing the same six tools |

---

## 19. Assumptions, limitations & future work

**Assumptions**
- Mock policy/claims/receipts only; single currency (INR); receipt *metadata* (no image OCR).
- Approval matrix and limits are illustrative, not a real company's.
- Confidence is model-reported + heuristic, not statistically calibrated.

**Limitations (POC)**
- No persistence/DB, no auth/RBAC, no real ERP/HR integration.
- Keyword retrieval by default (semantic retrieval is an optional flag).
- Single-agent; no multi-agent negotiation or human-in-the-loop UI beyond routing.

**What I'd do next (production)**
- **LLM access gateway** — replace mock/BYO-key with the **Azure Functions proxy** (server-side key, locked deployment, bearer auth, budget cap, rate limiting) so internal callers never see the secret.
- Receipt **OCR + fraud signals**; vector RAG over the full policy corpus; multi-currency/FX.
- Persistence (Postgres checkpointer), approval **human-in-the-loop** queue, RBAC, observability (LangSmith), and an eval harness with labeled claims + accuracy metrics.

---

## 20. How to run (README preview)

```bash
# 1. Install
pip install -r requirements.txt

# 2. Configure (copy and edit)
cp .env.example .env       # set LLM_MODE=mock to run with NO credentials

# 3a. CLI — single claim
python -m src.agent.run --claim data/claims/claim_02.json

# 3b. CLI — all sample claims (batch evidence)
python -m src.agent.run --all --explain

# 4. Streamlit UI
streamlit run ui/streamlit_app.py

# 5. Tests / eval
pytest -q
```

`LLM_MODE=mock` runs the entire pipeline deterministically with zero credentials; switch to `LLM_PROVIDER=azure` (+ your `AZURE_OPENAI_*` vars) for the real LLM and the live demo.

---

### Appendix A — decision rubric given to the LLM (sketch)
> *Approve* when all line items are within limits, eligible, and receipts are complete and the total is within the auto-approval ceiling. *Partially Approve* when some items are over limit or ineligible but the rest are valid — deduct the excess and cite the rule. *Reject* when the claim is for ineligible categories or clearly violates policy. *Manual Review* when information is missing/conflicting, a duplicate is suspected, the amount exceeds the auto-approval ceiling, or confidence is low. **Never invent limits or amounts — always call the tools. Always cite policy. When unsure, choose Manual Review.**
