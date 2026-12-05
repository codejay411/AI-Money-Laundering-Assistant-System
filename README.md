# AML Investigation Copilot — Agentic AI MVP

> **Synthetic banking demonstration | Not a production AML decision system.** This repository demonstrates an AI-assisted investigation workflow relevant to a large multinational bank. It is **not affiliated with any bank**, does not use real customer data or official regulatory policies, and does not perform live banking actions.

**Repository:** `ai-projects` — additional standalone experiments may coexist with this AML project.

## Contents

1. [Project overview](#project-overview)
2. [Quick start on Windows](#quick-start-on-windows)
3. [Prerequisites and dependencies](#prerequisites-and-dependencies)
4. [Groq and Jaeger configuration](#groq-and-jaeger-configuration)
5. [Architecture and end-to-end workflow](#architecture-and-end-to-end-workflow)
6. [Implemented MVP capabilities](#implemented-mvp-capabilities)
7. [Synthetic data and three demo scenarios](#synthetic-data-and-three-demo-scenarios)
8. [Seven AML policies](#seven-aml-policies)
9. [Governance, controls and human approval](#governance-controls-and-human-approval)
10. [Tracing and observability](#tracing-and-observability)
11. [Agent evaluation and LLM judge](#agent-evaluation-and-llm-judge)
12. [Hackathon demo runbook](#hackathon-demo-runbook)
13. [Troubleshooting and known limitations](#troubleshooting-and-known-limitations)
14. [Source code reference](#source-code-reference)

## Project overview

The **AML Investigation Copilot** helps an analyst investigate an already-generated suspicious-activity alert. It retrieves deterministic transaction evidence, searches a synthetic AML policy knowledge base, generates an evidence-grounded **advisory** assessment, and requests human approval before recording or simulating a case action. It includes execution tracing and evaluation tools to inspect what the AI did and how well it performed.

**Implemented architecture:** a **LangGraph multi-agent workflow**. An LLM **supervisor** plans each investigation and dispatches up to four **specialist agents in parallel**, each with its own allowlisted deterministic tools. A **policy agent** runs hybrid RAG, a **report writer** produces a structured report, and a **reviewer (critic)** sends drafts back for revision. The graph then **pauses at a LangGraph interrupt** for the analyst's decision, which can send the case back to the supervisor for re-investigation. It also has a Streamlit interface, OpenTelemetry instrumentation and an evaluation dashboard.

The earlier single-agent function-calling loop remains in [`agents/orchestrator.py`](fraud_investigation/agents/orchestrator.py) for reference, but the app and evaluations now use the graph.

**Out of scope:** generating AML alerts from a live transaction stream; live sanctions screening; bank integrations; actual account freezing, case closure or escalation; real regulatory reporting; production identity and access management.

### Technology stack

| Layer | Implementation |
|---|---|
| Interface | Streamlit |
| LLM | Groq API via the `groq` SDK; default model `openai/gpt-oss-120b` |
| Agent orchestration | LangGraph `StateGraph`: supervisor → parallel specialists → policy agent → writer ⇄ reviewer → human interrupt; `InMemorySaver` checkpointer |
| Structured output | Groq strict `json_schema` outputs generated from Pydantic models, with JSON-mode fallback and one repair retry |
| Analytics | Python + pandas |
| Policy retrieval | BM25 (`rank-bm25`) + ChromaDB semantic retrieval + Reciprocal Rank Fusion |
| Synthetic data | CSV files |
| Governance | Input validation, specialist allowlist with mandatory transaction analysis, deterministic report checks (citations, action consistency, screening rule), revision and re-investigation caps, HITL interrupt, PII redaction of trace and analyst notes |
| Tracing | Structured in-app trace events + OpenTelemetry OTLP/HTTP spans |
| Trace visualization | Optional separately running Jaeger |
| Evaluations | Golden cases, precision/recall/F1, reciprocal rank/MRR, LLM-as-a-judge (Groq) |
| Persistence | Local SQLite for evaluation history and judge results |

## Quick start on Windows

Run commands from the **repository root** (where `llm.py` and `requirements.txt` are located).

### 1. Clone and enter the project

```powershell
git clone https://github.com/25Shruti/ai-projects.git
cd ai-projects
```

If already cloned, open a PowerShell terminal in your local `ai-projects` folder; do not clone a second copy.

### 2. Create and activate a Python 3.12 virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell prevents activation, run commands using `.\.venv\Scripts\python.exe` directly instead.

### 3. Set up the Groq key

Create `.env` **in the repository root**:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Never commit your actual API key. The repository's `.gitignore` excludes `.env`.

### 4. Run the Streamlit application

```powershell
python -m streamlit run fraud_investigation/app.py
```

Open the URL shown by Streamlit (typically `http://localhost:8501`). Select an alert and click **Investigate Alert**.

**Execution note:** These instructions reflect the checked-in source and pinned dependencies. A clean install and a live API call have **not** been rerun as part of writing this documentation. Model availability and API quota depend on your Google account.

## Prerequisites and dependencies

- **Python 3.12** (the development environment used for this MVP), with `pip`.
- **Git** to clone/pull the repository.
- **Internet access** to call the Groq API and install dependencies.
- **Groq API key** from https://console.groq.com/keys.
- **Jaeger** only if you want to view OpenTelemetry spans in a graphical trace viewer. It is not necessary for the basic investigation UI.
- **Docker Desktop** only if using the optional Jaeger Docker command below; a separately installed Jaeger works too.

Root [`requirements.txt`](requirements.txt) pins the actual package versions. Important entries include `streamlit==1.67.0`, `groq==1.7.0`, `langgraph==1.2.22`, `chromadb==1.5.9`, `rank-bm25==0.2.2`, `pandas==3.1.1`, `python-dotenv==1.2.4`, `opentelemetry-sdk==1.45.2`, and `opentelemetry-exporter-otlp-proto-http==1.45.2`.

The root [`llm.py`](llm.py) calls `load_dotenv()` and creates the Groq client on first use, so the app can be imported without a key. It reads `GROQ_API_KEY`, plus two optional settings: `GROQ_MODEL` (default `openai/gpt-oss-120b`) and `GROQ_REASONING_EFFORT` (default `low`; applies to gpt-oss models only). The SDK retries 429 and 5xx errors up to four times.

## Groq and Jaeger configuration

### Groq API

All agents call the configured model through Groq's API. Structured outputs use Groq's strict `json_schema` mode, which is supported by `openai/gpt-oss-120b` and `openai/gpt-oss-20b`. Other models such as `llama-3.3-70b-versatile` automatically fall back to JSON mode with the schema in the prompt. If you hit rate limits on the free tier, set `GROQ_MODEL=openai/gpt-oss-20b`. If you receive a model-not-found error, check the current model list at https://console.groq.com/docs/models. The application does **not** host a local LLM.

### Optional Jaeger trace viewer

The checked-in repository **does not contain a Docker Compose file, Jaeger install script or proof of which local Jaeger distribution was previously installed**. The following is a suggested Docker-based setup, not a claim about the exact local command used during development:

```powershell
docker run --rm --name aml-jaeger -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one:latest
```

- Jaeger UI: `http://localhost:16686`
- App's default OTLP/HTTP endpoint: `http://localhost:4318/v1/traces`
- Optional environment override: `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`

For example, to override the endpoint in the same PowerShell session before starting Streamlit:

```powershell
$env:OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="http://localhost:4318/v1/traces"
python -m streamlit run fraud_investigation/app.py
```

A pinned, verified Jaeger image is preferable to `latest` for repeatable production-like setup. The exporter can be configured without a running Jaeger service, but spans will not be viewable until a compatible receiver is running.

## Architecture and end-to-end workflow

```mermaid
flowchart LR
  A["Intake & guardrails"] --> S["Supervisor (planner)"]
  S -->|"plan picks"| T["Transaction Analyst"]
  S -.-> K["KYC / CDD Analyst"]
  S -.-> N["Network Analyst"]
  S -.-> X["Sanctions Screener"]
  T --> P["Policy Agent (BM25 + ChromaDB + RRF)"]
  K --> P
  N --> P
  X --> P
  P --> W["Report Writer"]
  W --> R["Reviewer (critic)"]
  R -->|"revise (max 3 drafts)"| W
  R --> H["Human review (LangGraph interrupt)"]
  H -->|"further review + notes (max 1)"| S
  H --> F["Finalize: approval record + simulated action"]
```

Code: [`fraud_investigation/graph/`](fraud_investigation/graph/). See [`workflow.py`](fraud_investigation/graph/workflow.py) for the wiring and [`nodes.py`](fraud_investigation/graph/nodes.py) for the agents.

| Agent | What it does | Tools (deterministic) | LLM? |
|---|---|---|---|
| **Intake** | Validates IDs and loads the alert and customer | none | No |
| **Supervisor** | Picks the specialists and writes focus questions; on re-investigation, addresses the analyst's notes | none | Yes |
| **Transaction Analyst** *(always runs)* | Amounts vs history, rapid movement, international transfers | `analyze_transactions` | Yes |
| **KYC / CDD Analyst** | Whether the activity fits the customer's type, occupation, account age and KYC rating | `get_customer_profile` | Yes |
| **Network Analyst** | New counterparties, fan-out, pass-through ratio, new jurisdictions | `analyze_counterparties` | Yes |
| **Sanctions Screener** | Fuzzy match of counterparty names against a synthetic watchlist | `screen_counterparties` | Yes |
| **Policy Agent** | Writes a targeted policy query and runs the dual-query hybrid RAG | `search_aml_policy` | Yes |
| **Report Writer** | Writes the structured report (risk level, action code, cited policies, missing evidence); revises on reviewer feedback | none | Yes |
| **Reviewer** | Runs deterministic rule checks first, then an LLM critique; approves the draft or sends it back | none | Yes, skipped when a rule check already failed |
| **Human review** | `interrupt()` pauses the graph until the analyst approves, rejects or requests further review | none | No |
| **Finalize** | Records the approval and executes the simulated action | `approval.py` | No |

**Execution sequence**

1. **Trigger:** the analyst selects an alert and clicks **Investigate Alert**. A new LangGraph thread starts.
2. **Plan:** the supervisor chooses specialists. A guardrail drops any name that isn't allowlisted and always adds `transaction_analyst`.
3. **Parallel investigation:** the chosen specialists run in the same LangGraph superstep. Each one calls its tools and returns structured findings: indicators with evidence, mitigating factors and open questions. A reducer merges their results into the shared state.
4. **Policy research:** the policy agent turns the findings into one focused query. This is followed by the fixed disposition search, as before.
5. **Draft and critique loop:** the writer drafts the report. The reviewer blocks invalid action codes, mismatched action labels, closure at High risk, citations of policies that weren't retrieved, and closure while a screening match is unresolved (POL-007). It also flags figures that aren't in the evidence, and the LLM critic checks reasoning quality. There are at most 3 drafts; after that the case goes to the human with the issues listed.
6. **Human in the loop:** the graph pauses. **Approve** records the approval and runs the simulated action. **Reject** records the rejection. **Request further review** with notes sends the case back to the supervisor once, with the notes as input; the second time, it is recorded as further review.
7. **Observability and evaluation:** each agent emits trace events and OpenTelemetry spans (`agent.*`, `tool.*`, `llm.*`), and golden-case metrics are saved to SQLite.

A typical run makes about 6–9 LLM calls, depending on the plan and the number of revisions. The four specialists call the API in parallel, which can hit free-tier tokens-per-minute limits; the SDK retries automatically.

## Implemented MVP capabilities

### 1. Streamlit investigation workspace

- Three selectable synthetic alerts.
- Customer type, occupation, KYC risk rating, severity and alert description.
- One-click investigation.
- Transaction metrics: historical monthly average credit/debit, alert credit/debit, ratios against historical medians, new counterparties, international transfer count, rapid movement records and triggering transaction table.
- Hybrid RAG diagnostics: query text, BM25 ranking, ChromaDB semantic ranking, RRF ranking, retrieved policy contents.
- Generated investigation assessment and recommended action.
- HITL request/decision controls and approval audit record.
- Execution trace expander.
- Agent evaluation dashboard and optional LLM judge.
- Error diagnostics for investigation failures.

Source: [`fraud_investigation/app.py`](fraud_investigation/app.py).

### 2. Controlled multi-agent tool use

Agents never receive arbitrary tools. Each specialist's tools are fixed in the `SPECIALISTS` registry in [`nodes.py`](fraud_investigation/graph/nodes.py), and the arguments are always bound to the active customer and alert. The supervisor can only pick names from that registry. If a tool fails, the error is recorded as an evidence gap in the specialist's findings and the run doesn't crash. If the transaction evidence is missing, the investigation stops.

New deterministic tools are in [`specialist_tools.py`](fraud_investigation/tools/specialist_tools.py):

| Tool | Output |
|---|---|
| `get_customer_profile` | KYC rating, occupation, account age, historical max vs alert max transaction, prior alerts, historical countries and channels (customer name withheld) |
| `analyze_counterparties` | Per-counterparty name, country, synthetic jurisdiction tier and new/existing relationship; fan-in/fan-out; pass-through ratio |
| `screen_counterparties` | Fuzzy name match against [`watchlist.csv`](fraud_investigation/data/watchlist.csv): `POTENTIAL_MATCH` (≥ 0.82), `WEAK_MATCH` (≥ 0.70) or `NO_MATCH` |

### 3. Transaction behaviour analysis

[`transaction_analysis.py`](fraud_investigation/tools/transaction_analysis.py) implements:

- Historical transaction filter: dates before **1 November 2026**; synthetic history spans May–October 2026.
- Monthly total credit and debit; historical **mean** and **median**.
- Alert-triggering transaction credit and debit totals.
- Credit/debit ratios against historical monthly averages and medians.
- **New counterparties:** compare triggered counterparties against those seen historically.
- **International outgoing transfers:** triggered debits with country other than `IN`.
- **Rapid movement:** for each triggered incoming credit, look for subsequent triggered debits within **24 hours**, and report elapsed hours and outgoing amount as a percentage of that incoming credit.
- Retrieve the transactions referenced by the alert's `trigger_transaction_ids`.

These are deterministic descriptive/rule-based features, **not a trained anomaly-detection model**. A rapid-movement calculation does not establish that the exact same funds were transferred.

### 4. Hybrid policy RAG

[`policy_retriever.py`](fraud_investigation/rag/policy_retriever.py) parses seven Markdown policy sections, runs:

1. **BM25** lexical keyword ranking.
2. **ChromaDB** semantic vector ranking, using a persistent local collection.
3. **Reciprocal Rank Fusion**, with `k=60`, to combine both rankings.

The policy agent uses **two searches**: an LLM-generated investigation query and a fixed query about escalation, closure, missing evidence and human approval. Results are deduplicated by policy ID. The UI displays both queries and their intermediate rankings, not just the final retrieved text.

Tool-level validation permits `top_k` from **1 to 6** and a nonempty query of at most **500 characters**.

**Not implemented:** an explicit cross-encoder reranker, a tuned HNSW benchmark or live regulatory retrieval. Citations *are* now checked deterministically: the reviewer rejects reports that cite policies which were not retrieved.

### 5. Structured, reviewed AI reporting

The report writer returns a Pydantic `InvestigationReport` with these fields: summary points, risk level, risk points, plausible legitimate explanations, recommended action, `action_code`, justification, missing evidence, cited policy IDs and confidence. It is rendered as Markdown with the same three sections as before, and still ends with an `ACTION_CODE:` line, so the LLM judge and older tooling keep working.

Permitted action codes: `escalate_case`, `request_information`, `close_alert`.

The reviewer combines **deterministic checks**, which are guaranteed, with an **LLM critique**, which is advisory. Figures above 1,000 in the report that aren't found in the evidence are shown in the UI as warnings. The LLM judge is still available as an independent check after the run.

## Synthetic data and three demo scenarios

All source data is synthetic. Documentation uses **Customer 1 / 2 / 3** rather than personal or company names. The underlying CSV files remain unchanged for reproducibility.

### Dataset structure

| File | Actual fields |
|---|---|
| [`alerts.csv`](fraud_investigation/data/alerts.csv) | `alert_id`, `customer_id`, `trigger_transaction_ids`, `alert_timestamp`, `alert_type`, `alert_severity`, `alert_description`, `status` |
| [`customers.csv`](fraud_investigation/data/customers.csv) | `customer_id`, `customer_name`, `customer_type`, `occupation`, `kyc_risk_rating`, `account_open_date` |
| [`transactions.csv`](fraud_investigation/data/transactions.csv) | `transaction_id`, `customer_id`, `timestamp`, `amount_inr`, `direction`, `counterparty_id`, `country`, `channel` |
| [`counterparties.csv`](fraud_investigation/data/counterparties.csv) | `counterparty_id`, `counterparty_name`, `entity_type`, `country` (synthetic directory) |
| [`watchlist.csv`](fraud_investigation/data/watchlist.csv) | `list_entry_id`, `entry_name`, `list_type`, `country` (synthetic sanctions / adverse-media list) |

All three alerts are initially marked **Open** in `alerts.csv`.

### Customer profiles and scenarios

| Demo | Customer profile | Alert | Trigger transaction IDs | Focus |
|---|---|---|---|---|
| **Customer 1 — C101** | Individual, salaried employee; **Low** KYC risk | **AML-001**, High severity, Rapid Movement of Funds | `T101`, `T102` | Large domestic incoming credit, then rapid international outgoing transfer; compare timing, history and counterparties |
| **Customer 2 — C102** | Import/export business; **Medium** KYC risk | **AML-002**, Medium severity, Unusual High Value Transaction | `T201` | High-value international business payment; consider whether it fits business activity and history |
| **Customer 3 — C103** | Individual, independent consultant; **Medium** KYC risk | **AML-003**, Medium severity, Unusual Transaction Pattern | `T301`, `T302`, `T303` | Large incoming credit from a new counterparty followed by multiple outgoing transfers |

The following **triggering transactions** are reflected in the checked-in generator's scenario definitions; the committed CSV remains the authoritative file for actual execution:

| Alert | Transaction | Direction | Amount (INR) | Counterparty | Country |
|---|---|---|---:|---|---|
| AML-001 | T101 | Credit | 950,000 | CP_NEW1 | IN |
| AML-001 | T102 | Debit | 800,000 | CP_FOREIGN1 | AE |
| AML-002 | T201 | Debit | 1,200,000 | CP_SUPPLIER | SG |
| AML-003 | T301 | Credit | 600,000 | CP_NEW2 | IN |
| AML-003 | T302 | Debit | 250,000 | CP_UNKNOWN1 | IN |
| AML-003 | T303 | Debit | 200,000 | CP_UNKNOWN2 | IN |

Screening outcomes differ by design: **AML-001** gets a potential adverse-media match (Gulf Star General Trading FZE, 0.84), **AML-002** gets no match, and **AML-003** gets a weak match (Sunrise Ventures, 0.80).

For **AML-001**, the scenario is a ₹950,000 credit followed 2.5 hours later by a ₹800,000 international debit: approximately **84.21%** of the incoming amount. This is a pattern indicator, not proof of money laundering or definitive tracing of the same funds.

**Important generator caveat:** The checked-in `transactions.csv` uses timestamps such as `21-05-2026 09:00` and the analytics loader expects `%d-%m-%Y %H:%M`. However, [`generate_transactions.py`](fraud_investigation/data/generate_transactions.py) currently writes timestamps in `%Y-%m-%d %H:%M:%S` format. **Do not regenerate/overwrite the committed transactions CSV immediately before a demo** without first reconciling the format and retesting the application.

## Seven AML policies

All seven are in [`fraud_investigation/rag/aml_policy.md`](fraud_investigation/rag/aml_policy.md), labelled **DEMO-1.0 — Synthetic training document**. These are **not official policies of any bank**.

| ID | Exact policy title | Key requirements |
|---|---|---|
| **POL-001** | Transaction Behaviour Review | Compare flagged amounts, frequency, counterparties and geography with customer history; unusual activity is not proof |
| **POL-002** | Rapid Movement of Funds | Review time between transfers, relative amounts, source of funds, beneficiary and economic rationale; temporal proximity does not prove identical funds |
| **POL-003** | International Transfers | Check beneficiary, stated purpose, geographic history, applicable sanctions results and supporting documentation; international payments are not automatically suspicious |
| **POL-004** | Customer Due Diligence | Consider KYC, occupation, business activity, risk rating and available documents; low KYC risk does not negate significant indicators |
| **POL-005** | Escalation and Case Closure | Escalate unexplained material risk; recommend closure only with sufficient explanation and required checks; final decision remains human |
| **POL-006** | Investigation Documentation | Record alert/customer IDs, transaction evidence, indicators, policy references, missing evidence, recommended action and human decision; maintain auditability |
| **POL-007** | Counterparty and Sanctions Screening | Screen new/unfamiliar counterparties; potential matches need human disposition; AI cannot clear a match; no closure with an unresolved potential match |

The entire authoritative policy text is available through the linked Markdown file. **The synthetic watchlist screener is a demonstration only and is not equivalent to a real sanctions-screening service.**

## Governance, controls and human approval

### Implemented controls

| Control | Actual behaviour |
|---|---|
| Agent / tool allowlist | Supervisor can only dispatch registered specialists; non-allowlisted names are dropped and logged (`guardrail_adjusted_plan`); `transaction_analyst` is mandatory |
| Input format validation | Customer IDs must match `C` + 3–8 digits; alert IDs must match `AML-` + 3–8 digits |
| Tool argument binding | Specialist tools are always called with the active customer and alert; the LLM never supplies them |
| Policy search validation | Nonempty query, length ≤ 500, integer `top_k` 1–6 |
| Bounded execution | Max 3 report drafts, 1 analyst-requested re-investigation, LangGraph recursion limit 60 |
| Deterministic report checks | Valid action code matching the label, valid risk level, no closure at High risk, only retrieved policies cited, no closure with an unresolved potential screening match |
| Data minimisation | Customer name withheld from all LLM prompts; analyst notes PII-redacted before reaching agents |
| Final recommendation parsing | Exactly one permitted `ACTION_CODE` is accepted; invalid/missing code disables approval in UI |
| HITL | LangGraph `interrupt()` pauses the run; analyst chooses **Approve**, **Reject** or **Request Further Review** (with notes → re-investigation); unresolved reviewer issues are shown first |
| Approval audit record | Request ID, alert/customer IDs, action, status, created/decided timestamps, analyst ID |
| Execution gate | Approved status, analyst and decision timestamp required |
| Basic trace redaction | Recursively masks email and Indian mobile-number patterns in structured trace event details |
| Evidence-based prompting | Instructions prohibit fabricated evidence, automatic final decisions and treating suspicion as guilt |

### Exact action semantics

- **`escalate_case`** — approved request produces a **simulated success** record; no live case API is invoked.
- **`request_information`** — approved request produces **REVIEW_RECORDED**; no real customer message is sent.
- **`close_alert`** — approved request produces **REVIEW_RECORDED**; no CSV status change or live case closure occurs.
- **`freeze_account`** — appears in the approval module's internal allowed actions, but is **not a permitted agent recommendation** and is **not exposed in the current UI**; any module-level result is simulated.

**Crucial boundary:** Human approval gates **final action recording/simulation**, **not** the two read-only analysis/retrieval tools. The analyst identity is typed into a text field, not authenticated by enterprise SSO. Graph state, including the approval, lives in an in-memory LangGraph checkpointer that is lost when the process restarts. It is not an immutable enterprise audit database. Swap in `SqliteSaver` or `PostgresSaver` for durability.

Sources: [`approval.py`](fraud_investigation/governance/approval.py), [`guardrails.py`](fraud_investigation/governance/guardrails.py).

## Tracing and observability

The application implements **two distinct trace mechanisms**.

### A. Structured application execution trace

Each investigation gets an application UUID `trace_id`. Timestamped events are recorded and displayed in the **Execution Trace** Streamlit expander. Events include:

- `investigation_started`, `investigation_completed`, `investigation_failed`
- `agent_started` / `agent_completed` per agent, with duration
- `plan_created` and `guardrail_adjusted_plan`
- `tool_requested` with agent, tool and arguments; `tool_completed` with duration, success and a summary of result keys
- `findings_reported`, `draft_written`, `review_completed`
- `human_decision` and `reinvestigation_requested`
- `guardrail_blocked` for invalid inputs or policy queries

The structured trace is not a complete stored transcript of every raw prompt, token or tool payload.

### B. OpenTelemetry distributed spans

[`telemetry.py`](fraud_investigation/observability/telemetry.py) sets service name `aml-investigation-copilot` and deployment environment `demo`, then configures an OTLP HTTP batch exporter.

Instrumented span names:

| Span | Purpose |
|---|---|
| `aml.investigation` / `aml.human_decision` | Root span for the initial run / the resumed run |
| `agent.<name>` | One span per agent node (supervisor, specialists, policy_agent, report_writer, reviewer, finalize) |
| `tool.<name>` | Each deterministic tool call |
| `llm.<agent>` | Each structured Groq call, with the model name |

**Jaeger walkthrough:** Start Jaeger with OTLP HTTP reception, run an investigation, open `http://localhost:16686`, select service `aml-investigation-copilot`, then search. The code's application UUID and OpenTelemetry's trace ID are **not explicitly linked**. Exporter configuration does not prove successful trace ingestion.

**Privacy limitation:** Basic email/phone masking does not remove all personal information, customer identifiers, transaction values or exception content. This is safe only with synthetic data.

## Agent evaluation and LLM judge

### A. Golden evaluation dataset

[`golden_dataset.py`](fraud_investigation/evals/golden_dataset.py) defines **three** evaluation cases:

| Alert | Expected tool names | Expected policy IDs |
|---|---|---|
| AML-001 | all five tools (`analyze_transactions`, `get_customer_profile`, `analyze_counterparties`, `screen_counterparties`, `search_aml_policy`) | POL-002, POL-003, POL-007 |
| AML-002 | same | POL-001, POL-004 |
| AML-003 | same | POL-001, POL-005 |

Because the supervisor chooses specialists dynamically, tool recall shows whether it dispatched the specialists each case needs.

### B. Quantitative metrics

[`agent_evaluator.py`](fraud_investigation/evals/agent_evaluator.py) and [`record_evaluation.py`](fraud_investigation/evals/record_evaluation.py) compute:

- **Tool precision, recall and F1:** compare unique requested tool names with expected tools.
- **Policy precision, recall and F1:** compare retrieved policy IDs against golden expected IDs.
- **Reciprocal rank:** inverse of rank of first expected policy found; the dashboard reports the average as **MRR**.

**Limits:** Tool F1 uses sets, so it does **not** penalize duplicate tool calls or test full argument correctness and ordering. Policy ID overlap does **not** prove grounded report citations. Three golden cases are demonstration coverage, not a production benchmark.

### C. Evaluation persistence and dashboard

[`eval_store.py`](fraud_investigation/evals/eval_store.py) stores run records in local SQLite `fraud_investigation/evals/evaluations.db` (ignored by Git). Saved fields include run ID, timestamp, alert, status/error, trace ID, requested tools, retrieved policies and metrics.

[`dashboard.py`](fraud_investigation/evals/dashboard.py) displays investigation count, average tool F1, average policy recall, MRR, run history, a policy metric trend and selected-run details.

### D. LLM-as-a-judge

Click **Run LLM Judge** after an investigation. [`llm_judge.py`](fraud_investigation/evals/llm_judge.py) sends the report and its supporting transaction/policy evidence to a separate Groq call, with structured Pydantic output:

- Extract material factual claims and mark each **supported / unsupported**, with explanation.
- Calculate **groundedness = supported claims ÷ assessed claims** (zero if no claims).
- Produce **decision quality score (0–1)**, recommended decision and explanation, considering missed risks, premature closure and unjustified escalation.
- Save and display the result, including claim-level assessments.

The judge uses the **same configured model family**, not a separate vendor. It is an **optional post-hoc quality assessment**, not a guaranteed objective truth test or an automatic decision gate.

### Running evaluation scripts

From the repository root, with the environment activated and API key configured:

```powershell
python -m fraud_investigation.evals.agent_evaluator
```

This runs the three golden cases through the LangGraph workflow, up to the human-review interrupt. These call the Groq API and may consume quota. These calls have not been run against the live API during this update.

**Offline tests (no API key needed).** These use a fake LLM, a fake Groq client and fake retrieval to cover graph routing, the reviewer loop, guardrails, the interrupt and resume, re-investigation, the new tools, the Groq structured-output layer and the legacy tool-calling loop:

```powershell
python -m pip install pytest
python -m pytest tests
```

## Hackathon demo runbook

### Pre-demo checklist

- [ ] Open terminal at repository root; activate `.venv`.
- [ ] Confirm `GROQ_API_KEY` is available in local `.env`; never show the key on screen.
- [ ] Verify Groq model access, rate limits and internet connectivity.
- [ ] Launch `python -m streamlit run fraud_investigation/app.py`.
- [ ] Confirm all three alert IDs appear.
- [ ] Optionally start Jaeger; confirm `http://localhost:16686` loads.
- [ ] Run a full investigation and inspect its trace, approval UI and evaluation dashboard before the live session.
- [ ] Keep the synthetic policy document and this README accessible.

### Suggested 8–10-minute live demo

| Step | Action | Talking point |
|---|---|---|
| 1 | Select **AML-001 / Customer 1** | The alert comes from an assumed upstream detection system; this MVP begins at investigation |
| 2 | Click **Investigate Alert**; show the **Multi-Agent Workflow** graph and **Supervisor Plan** | The supervisor chose these specialists for this alert, and they ran in parallel |
| 2b | Open the **Specialist Findings** tabs | Each agent's indicators, evidence, mitigating factors and open questions; for AML-001, the screening match |
| 3 | Show transaction behaviour | Historical averages/medians, large-value deviations, new counterparties, rapid movement and cross-border transfer |
| 4 | Expand policy retrieval | Show BM25 vs ChromaDB vs RRF, two query types and actual synthetic policy passages |
| 5 | Read the AI assessment and **Revision history** | The reviewer critiques the writer; rule checks block bad citations and unsafe closures |
| 6 | Type a note and click **Request Further Review**, then **Approve** | The graph resumes from its interrupt, re-plans using your notes, then runs the **simulated** action |
| 7 | Expand Execution Trace; optionally Jaeger | Show structured event trail and OpenTelemetry spans |
| 8 | Open evaluation dashboard; run LLM judge | Show tool/retrieval metrics and claim-level groundedness / decision quality |

If time permits, select **AML-002** (business international payment) or **AML-003** (ambiguous multi-transfer pattern) to demonstrate that scenarios differ. **Do not promise a specific LLM recommendation or numerical evaluation score** without running that case.

### 30-second presentation summary

> “This is an AI-assisted AML Investigation Copilot built for a synthetic enterprise banking scenario. It runs a LangGraph multi-agent workflow: a supervisor plans the investigation, parallel specialists analyse transactions, KYC, the counterparty network and screening, a policy agent retrieves the relevant rules, and a writer–critic loop produces a checked report before the graph pauses for the human decision. The analytics are deterministic, while policy retrieval combines BM25, ChromaDB and reciprocal-rank fusion. The agent generates an evidence-oriented advisory assessment and proposed action, which requires human approval before any simulated case action. We also implemented structured traces, OpenTelemetry instrumentation, golden-case tool and retrieval evaluations, persistent evaluation history, and an optional LLM judge for groundedness and decision quality.”

## Troubleshooting and known limitations

| Symptom | Check |
|---|---|
| Missing `GROQ_API_KEY` | Create `.env` at repository root and run from there |
| Groq API/model failure | `GROQ_MODEL` value, key, rate limits (try `openai/gpt-oss-20b`) and internet |
| Python import error | Activate correct venv; run Streamlit from repository root |
| ChromaDB error | Installed package versions and writable local `rag/chroma_db` |
| Jaeger shows no service | Receiver running on port 4318, exporter endpoint, traces emitted and batch export completed |
| No evaluation records | Run an investigation; check local SQLite file and write permissions |
| No actionable recommendation | Verify model output has exactly one valid `ACTION_CODE` line |
| Inconsistent alert context | See Streamlit state caveat below; refresh and rerun the selected case |

**Known boundaries / issues requiring further validation**

1. **No real bank integration:** synthetic CSVs and synthetic policies only; no core banking, sanctions, KYC API, external case system, SAR submission or live financial action.
2. **In-memory graph state:** the LangGraph checkpointer is in-memory, so paused investigations are lost when Streamlit restarts. Specialists share one model, so the agents are role-prompted rather than independently trained.
3. **No upstream trained detection model:** pre-generated alerts; rule-based investigation indicators only.
4. **No enterprise identity controls:** analyst ID is typed; no SSO/RBAC, maker-checker verification or durable immutable approval ledger.
5. **Limited redaction:** email/Indian phone patterns in structured event details, not comprehensive PII controls.
6. **Partial grounding checks:** the reviewer verifies policy IDs and flags unmatched figures, but it doesn't verify every qualitative claim. The LLM judge evaluates that after the run.
7. **Small evaluation set:** only three golden scenarios; no production false-positive/false-negative assessment.
8. **LLM judge scope:** the judge evaluates the most recent investigation in the session (`latest_investigation`), which may differ from the alert currently selected.
9. **Generator timestamp mismatch:** regenerating transactions without adjusting the timestamp format may break the analytics loader.
10. **Local-only observability:** OpenTelemetry export configured; Jaeger ingestion must be verified separately.
11. **No production-scale infrastructure:** no autoscaling, queues, vLLM, quantization, GPU serving, distributed feature store or tuned HNSW.
12. **No live execution test in this documentation pass:** README reflects reviewed code and checked-in synthetic data, not a verified deployment.

## Source code reference

| File | Role |
|---|---|
| [`llm.py`](llm.py) | Groq client, `generate_response`, `generate_structured` (strict schema, fallback, repair), model selection |
| [`fraud_investigation/app.py`](fraud_investigation/app.py) | Streamlit UI, investigation trigger, HITL, traces, judge and dashboard |
| [`graph/workflow.py`](fraud_investigation/graph/workflow.py) | LangGraph wiring, checkpointer, `start_investigation` / `resume_investigation` / `get_investigation`, Graphviz diagram |
| [`graph/nodes.py`](fraud_investigation/graph/nodes.py) | All agent nodes, routers, specialist registry, deterministic review checks, report rendering |
| [`graph/state.py`](fraud_investigation/graph/state.py) | Graph state with reducers; Pydantic output schemas |
| [`graph/prompts.py`](fraud_investigation/graph/prompts.py) | Per-agent system prompts |
| [`graph/llm_client.py`](fraud_investigation/graph/llm_client.py) | Traced structured LLM call used by every agent (the seam that tests stub) |
| [`tools/specialist_tools.py`](fraud_investigation/tools/specialist_tools.py) | Customer profile, counterparty network and watchlist screening tools |
| [`agents/orchestrator.py`](fraud_investigation/agents/orchestrator.py) | Legacy single-agent loop using Groq tool calling (no longer used by the app) |
| [`agents/investigator.py`](fraud_investigation/agents/investigator.py) | Shared `AML_ANALYST_RULES` and legacy report instructions |
| [`tools/transaction_analysis.py`](fraud_investigation/tools/transaction_analysis.py) | Historical comparisons and alert-pattern analysis |
| [`rag/policy_retriever.py`](fraud_investigation/rag/policy_retriever.py) | BM25, ChromaDB, RRF and dual-query retrieval |
| [`rag/aml_policy.md`](fraud_investigation/rag/aml_policy.md) | Seven synthetic policies |
| [`governance/guardrails.py`](fraud_investigation/governance/guardrails.py) | Validation and basic trace PII redaction |
| [`governance/approval.py`](fraud_investigation/governance/approval.py) | Human decision records and simulated action gate |
| [`observability/telemetry.py`](fraud_investigation/observability/telemetry.py) | OpenTelemetry OTLP/HTTP exporter |
| [`evals/golden_dataset.py`](fraud_investigation/evals/golden_dataset.py) | Three golden evaluation cases |
| [`evals/agent_evaluator.py`](fraud_investigation/evals/agent_evaluator.py) | Tool and policy metric functions; golden-case runner |
| [`evals/record_evaluation.py`](fraud_investigation/evals/record_evaluation.py) | Per-investigation metrics and recording |
| [`evals/eval_store.py`](fraud_investigation/evals/eval_store.py) | SQLite storage |
| [`evals/dashboard.py`](fraud_investigation/evals/dashboard.py) | Evaluation dashboard |
| [`evals/llm_judge.py`](fraud_investigation/evals/llm_judge.py) | Groundedness and decision-quality assessment |
| [`data/alerts.csv`](fraud_investigation/data/alerts.csv) | Three alert records |
| [`data/customers.csv`](fraud_investigation/data/customers.csv) | Three synthetic customer profiles |
| [`data/transactions.csv`](fraud_investigation/data/transactions.csv) | Historical and alert-trigger transactions |
| [`data/generate_transactions.py`](fraud_investigation/data/generate_transactions.py) | Historical synthetic data generator; see timestamp warning |
| [`tests/test_langgraph_workflow.py`](tests/test_langgraph_workflow.py) | Offline tests for the graph and the new tools |

---

**Accuracy note:** The above describes the repository's implemented MVP, based on source inspection. It intentionally separates existing code, externally required services, demo-only simulated behaviour, known issues and proposed production enhancements.
