"""Agent nodes for the LangGraph AML investigation workflow.

Flow:
    intake -> supervisor -> [specialists in parallel] -> policy_agent
           -> report_writer <-> reviewer -> human_review (interrupt)
           -> finalize            (or back to supervisor on further review)
"""

import json
import re
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

import pandas as pd
from langgraph.types import interrupt

from fraud_investigation.governance.approval import (
    decide_approval,
    execute_approved_action,
    request_approval,
)
from fraud_investigation.governance.guardrails import (
    redact_pii,
    sanitize_trace,
    validate_investigation,
    validate_policy_search,
)
from fraud_investigation.graph import llm_client, prompts
from fraud_investigation.graph.state import (
    CriticVerdict,
    InvestigationReport,
    InvestigationState,
    PolicyQuery,
    SpecialistFindings,
    SupervisorPlan,
)
from fraud_investigation.observability.telemetry import get_tracer
from fraud_investigation.rag.policy_retriever import (
    search_investigation_and_disposition_policies,
)
from fraud_investigation.tools.specialist_tools import (
    analyze_counterparties,
    get_customer_profile,
    screen_counterparties,
)
from fraud_investigation.tools.transaction_analysis import analyze_transactions

tracer = get_tracer()

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

RECOMMENDATION_CODES = {"escalate_case", "request_information", "close_alert"}
ACTION_KEYWORDS = {
    "escalate_case": "escalat",
    "request_information": "request",
    "close_alert": "clos",
}
RISK_LEVELS = {"High", "Medium", "Low"}
HUMAN_DECISIONS = {"APPROVED", "REJECTED", "FURTHER_REVIEW"}

MAX_DRAFTS = 3            # writer <-> reviewer revision cap
MAX_REINVESTIGATIONS = 1  # analyst "further review" loops back to supervisor
POLICY_TOP_K = 3

# Specialist registry: the supervisor may only dispatch these (allowlist).
SPECIALISTS = {
    "transaction_analyst": {
        "label": "Transaction Analyst",
        "description": "Amounts vs history, rapid movement, international transfers.",
        "tools": {"analyze_transactions": analyze_transactions},
    },
    "kyc_analyst": {
        "label": "KYC / CDD Analyst",
        "description": "Fit of activity with customer type, occupation, account age, KYC rating.",
        "tools": {"get_customer_profile": get_customer_profile},
    },
    "network_analyst": {
        "label": "Network Analyst",
        "description": "New counterparties, fan-out, pass-through ratio, new jurisdictions.",
        "tools": {"analyze_counterparties": analyze_counterparties},
    },
    "sanctions_screener": {
        "label": "Sanctions Screener",
        "description": "Counterparty names vs sanctions / adverse-media watchlist.",
        "tools": {"screen_counterparties": screen_counterparties},
    },
}
MANDATORY_SPECIALISTS = ["transaction_analyst"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _event(state: InvestigationState, name: str, details: dict) -> dict:
    return {
        "trace_id": state.get("trace_id"),
        "timestamp": _now(),
        "event": name,
        "details": sanitize_trace(details),
    }


def _json(value) -> str:
    return json.dumps(value, indent=1, default=str)


def _llm_customer(state: InvestigationState) -> dict:
    """Customer view sent to the LLM - the name is withheld (data minimisation)."""
    return {k: v for k, v in (state.get("customer") or {}).items() if k != "customer_name"}


def _llm_alert(state: InvestigationState) -> dict:
    alert = state.get("alert") or {}
    return {k: alert.get(k) for k in (
        "alert_id", "alert_type", "alert_severity", "alert_description",
        "alert_timestamp", "trigger_transaction_ids",
    )}


def _valid_findings(state: InvestigationState) -> dict:
    return {
        name: f for name, f in (state.get("findings") or {}).items()
        if "error" not in f
    }


def agent_node(name: str):
    """Wrap a node with an OpenTelemetry span and start/complete trace events."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(state: InvestigationState) -> dict:
            started_event = _event(state, "agent_started", {"agent": name})
            started = time.perf_counter()
            with tracer.start_as_current_span(f"agent.{name}") as span:
                span.set_attribute("agent.name", name)
                span.set_attribute("aml.alert_id", state.get("alert_id", ""))
                update = fn(state) or {}
            completed_event = _event(state, "agent_completed", {
                "agent": name,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            })
            return {
                **update,
                "trace": [started_event, *update.get("trace", []), completed_event],
            }
        return wrapper
    return decorator


def _run_tool(state, agent, tool_name, fn, args, events):
    events.append(_event(state, "tool_requested", {
        "agent": agent, "tool": tool_name, "arguments": args,
    }))
    started = time.perf_counter()
    with tracer.start_as_current_span(f"tool.{tool_name}") as span:
        span.set_attribute("tool.name", tool_name)
        span.set_attribute("agent.name", agent)
        try:
            result = fn(**args)
        except Exception as exc:  # tool failures become evidence gaps, not crashes
            result = {"error": f"{type(exc).__name__}: {exc}"}
        span.set_attribute("tool.success", "error" not in result)
    events.append(_event(state, "tool_completed", {
        "agent": agent,
        "tool": tool_name,
        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        "success": "error" not in result,
        "result_summary": list(result.keys()) if isinstance(result, dict) else [],
    }))
    return result


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

@agent_node("intake")
def intake(state: InvestigationState) -> dict:
    """Validate identifiers and load the alert and customer records."""
    customer_id, alert_id = state.get("customer_id"), state.get("alert_id")

    validation = validate_investigation(customer_id, alert_id)
    if "error" in validation:
        return {
            "error": validation["error"],
            "trace": [_event(state, "guardrail_blocked", {"reason": validation["error"]})],
        }

    alerts = pd.read_csv(DATA_DIR / "alerts.csv")
    customers = pd.read_csv(DATA_DIR / "customers.csv")
    alert_rows = alerts[(alerts["alert_id"] == alert_id) & (alerts["customer_id"] == customer_id)]
    customer_rows = customers[customers["customer_id"] == customer_id]

    if alert_rows.empty or customer_rows.empty:
        return {
            "error": "Alert or customer not found.",
            "trace": [_event(state, "intake_failed", {"customer_id": customer_id, "alert_id": alert_id})],
        }

    return {
        "alert": json.loads(alert_rows.iloc[0].to_json()),
        "customer": json.loads(customer_rows.iloc[0].to_json()),
        "error": None,
        "draft_count": 0,
        "reinvestigation_count": 0,
        "trace": [_event(state, "investigation_started", {
            "customer_id": customer_id, "alert_id": alert_id,
        })],
    }


@agent_node("supervisor")
def supervisor(state: InvestigationState) -> dict:
    """Plan the investigation: choose specialists and focus questions."""
    feedback = state.get("analyst_feedback") or []
    catalog = "\n".join(
        f"- {name}: {spec['description']}" for name, spec in SPECIALISTS.items()
    )
    prompt = (
        f"Alert:\n{_json(_llm_alert(state))}\n\n"
        f"Customer profile:\n{_json(_llm_customer(state))}\n\n"
        f"Available specialists:\n{catalog}\n\n"
        f"Analyst feedback from previous review passes:\n"
        f"{_json(feedback) if feedback else 'None'}"
    )
    raw = llm_client.call_structured(
        agent="supervisor",
        system_instruction=prompts.SUPERVISOR,
        prompt=prompt,
        schema=SupervisorPlan,
    )

    # Guardrail: allowlist specialists and enforce mandatory ones.
    requested = [str(s).strip() for s in raw.get("specialists", [])]
    selected = [s for s in dict.fromkeys(requested) if s in SPECIALISTS]
    rejected = [s for s in requested if s not in SPECIALISTS]
    added = [m for m in MANDATORY_SPECIALISTS if m not in selected]
    selected = added + selected

    plan = {
        "pass": (state.get("reinvestigation_count") or 0) + 1,
        "specialists": selected,
        "requested": requested,
        "rationale": raw.get("rationale", ""),
        "focus_questions": raw.get("focus_questions", []),
    }

    events = [_event(state, "plan_created", {
        "pass": plan["pass"], "specialists": selected,
    })]
    if rejected or added:
        events.append(_event(state, "guardrail_adjusted_plan", {
            "rejected_specialists": rejected, "added_mandatory": added,
        }))

    return {"plan": plan, "plan_history": [plan], "trace": events}


def make_specialist(name: str):
    """Build a specialist node: run its deterministic tools, then interpret them."""
    spec = SPECIALISTS[name]

    @agent_node(name)
    def specialist(state: InvestigationState) -> dict:
        events: list = []
        args = {"customer_id": state["customer_id"], "alert_id": state["alert_id"]}
        results = {
            tool_name: _run_tool(state, name, tool_name, fn, args, events)
            for tool_name, fn in spec["tools"].items()
        }

        errors = [f"{t}: {r['error']}" for t, r in results.items() if "error" in r]
        if errors:
            return {
                "tool_results": results,
                "findings": {name: {"error": "; ".join(errors)}},
                "trace": events,
            }

        plan = state.get("plan") or {}
        prompt = (
            f"Alert:\n{_json(_llm_alert(state))}\n\n"
            f"Customer profile:\n{_json(_llm_customer(state))}\n\n"
            f"Supervisor focus questions:\n{_json(plan.get('focus_questions', []))}\n\n"
            f"Analyst feedback:\n{_json(state.get('analyst_feedback') or 'None')}\n\n"
            f"Tool output:\n{_json(results)}"
        )
        findings = llm_client.call_structured(
            agent=name,
            system_instruction=prompts.SPECIALIST.format(role=prompts.SPECIALIST_ROLES[name]),
            prompt=prompt,
            schema=SpecialistFindings,
        )
        events.append(_event(state, "findings_reported", {
            "agent": name, "indicator_count": len(findings.get("indicators", [])),
        }))
        return {"tool_results": results, "findings": {name: findings}, "trace": events}

    specialist.__name__ = name
    return specialist


@agent_node("policy_agent")
def policy_agent(state: InvestigationState) -> dict:
    """Formulate a targeted policy query and run hybrid RAG retrieval."""
    analysis = (state.get("tool_results") or {}).get("analyze_transactions")
    if not analysis or "error" in analysis:
        reason = (analysis or {}).get("error", "transaction evidence missing")
        return {
            "error": f"Investigation stopped: {reason}",
            "trace": [_event(state, "investigation_failed", {"reason": reason})],
        }

    raw = llm_client.call_structured(
        agent="policy_agent",
        system_instruction=prompts.POLICY_AGENT,
        prompt=(
            f"Alert:\n{_json(_llm_alert(state))}\n\n"
            f"Specialist findings:\n{_json(_valid_findings(state))}"
        ),
        schema=PolicyQuery,
    )

    events: list = []
    query = (raw.get("query") or "").strip()
    validation = validate_policy_search(query, POLICY_TOP_K)
    if "error" in validation:
        events.append(_event(state, "guardrail_blocked", {
            "tool": "search_aml_policy", "reason": validation["error"],
        }))
        alert = state.get("alert") or {}
        query = f"{alert.get('alert_type', '')}: {alert.get('alert_description', '')}"[:300]

    result = _run_tool(
        state, "policy_agent", "search_aml_policy",
        lambda **kw: search_investigation_and_disposition_policies(**kw),
        {"investigation_query": query, "top_k": POLICY_TOP_K},
        events,
    )
    if "error" in result:
        return {"error": f"Policy retrieval failed: {result['error']}", "trace": events}

    return {
        "policy_query": query,
        "policy_diagnostics": {**result, "query": query, "rationale": raw.get("rationale", "")},
        "retrieved_policies": result["results"],
        "trace": events,
    }


@agent_node("report_writer")
def report_writer(state: InvestigationState) -> dict:
    """Draft (or revise) the structured advisory report."""
    draft_number = (state.get("draft_count") or 0) + 1
    previous_review = state.get("review") if draft_number > 1 else None

    tool_results = state.get("tool_results") or {}
    evidence = {k: v for k, v in tool_results.items() if "error" not in v}
    policies = [
        {"policy_id": p["policy_id"], "content": p["content"]}
        for p in state.get("retrieved_policies") or []
    ]

    revision_block = ""
    if previous_review:
        revision_block = (
            f"\n\nPREVIOUS DRAFT:\n{_json(state.get('report'))}\n\n"
            f"REVIEWER FEEDBACK - fix all of these:\n"
            f"{_json(previous_review.get('deterministic_issues', []) + previous_review.get('critic_issues', []))}\n"
            f"Instructions: {previous_review.get('revision_instructions', '')}"
        )

    report = llm_client.call_structured(
        agent="report_writer",
        system_instruction=prompts.REPORT_WRITER,
        prompt=(
            f"Alert:\n{_json(_llm_alert(state))}\n\n"
            f"Customer profile:\n{_json(_llm_customer(state))}\n\n"
            f"Specialist findings:\n{_json(_valid_findings(state))}\n\n"
            f"Tool evidence:\n{_json(evidence)}\n\n"
            f"Retrieved policies:\n{_json(policies)}\n\n"
            f"Analyst feedback:\n{_json(state.get('analyst_feedback') or 'None')}"
            f"{revision_block}"
        ),
        schema=InvestigationReport,
        max_output_tokens=6000,
    )
    report["action_code"] = str(report.get("action_code", "")).strip().lower()
    report["risk_level"] = str(report.get("risk_level", "")).strip().title()
    report["cited_policy_ids"] = [str(p).strip().upper() for p in report.get("cited_policy_ids", [])]

    return {
        "report": report,
        "report_markdown": render_report_markdown(report),
        "draft_count": draft_number,
        "trace": [_event(state, "draft_written", {
            "draft": draft_number,
            "action_code": report["action_code"],
            "risk_level": report["risk_level"],
            "cited_policy_ids": report["cited_policy_ids"],
        })],
    }


@agent_node("reviewer")
def reviewer(state: InvestigationState) -> dict:
    """Critic: deterministic policy checks first, then an LLM review."""
    report = state.get("report") or {}
    draft = state.get("draft_count") or 0

    blocking = deterministic_review(state)
    warnings = unverified_figures(state)

    if blocking:
        # Skip the LLM call - the draft must be revised regardless.
        critic = {
            "approved": False,
            "issues": [],
            "revision_instructions": "Resolve the rule violations listed.",
        }
    else:
        critic = llm_client.call_structured(
            agent="reviewer",
            system_instruction=prompts.REVIEWER,
            prompt=(
                f"Draft report:\n{_json(report)}\n\n"
                f"Specialist findings:\n{_json(_valid_findings(state))}\n\n"
                f"Tool evidence:\n{_json(state.get('tool_results'))}\n\n"
                f"Retrieved policies:\n{_json([p['policy_id'] + ': ' + p['content'] for p in state.get('retrieved_policies') or []])}\n\n"
                f"Figures not found in evidence (verify): {_json(warnings)}"
            ),
            schema=CriticVerdict,
        )

    approved = not blocking and bool(critic.get("approved"))
    review = {
        "draft": draft,
        "approved": approved,
        "final": approved or draft >= MAX_DRAFTS,
        "deterministic_issues": blocking,
        "critic_approved": bool(critic.get("approved")),
        "critic_issues": critic.get("issues", []),
        "revision_instructions": critic.get("revision_instructions", ""),
        "unverified_figures": warnings,
        "action_code": report.get("action_code"),
    }

    return {
        "review": review,
        "review_history": [review],
        "trace": [_event(state, "review_completed", {
            "draft": draft,
            "approved": approved,
            "deterministic_issue_count": len(blocking),
            "critic_issue_count": len(review["critic_issues"]),
        })],
    }


def human_review(state: InvestigationState) -> dict:
    """Pause the graph until an analyst decides (LangGraph interrupt).

    Not wrapped in a span: interrupt() raises to suspend the graph, and the
    node re-runs from the top when resumed.
    """
    report = state.get("report") or {}
    review = state.get("review") or {}
    action = report.get("action_code") if report.get("action_code") in RECOMMENDATION_CODES else None
    count = state.get("reinvestigation_count") or 0

    decision = interrupt({
        "alert_id": state.get("alert_id"),
        "recommended_action": action,
        "risk_level": report.get("risk_level"),
        "review_passed": review.get("approved", False),
        "unresolved_issues": (
            [] if review.get("approved")
            else review.get("deterministic_issues", []) + review.get("critic_issues", [])
        ),
        "reinvestigations_remaining": MAX_REINVESTIGATIONS - count,
        "allowed_decisions": sorted(HUMAN_DECISIONS),
    }) or {}

    choice = decision.get("decision")
    analyst = str(decision.get("analyst") or "").strip()
    notes = redact_pii(str(decision.get("notes") or "").strip())[:1000]

    reinvestigate = (
        choice == "FURTHER_REVIEW" and bool(notes) and count < MAX_REINVESTIGATIONS
    )
    human = {
        "decision": choice,
        "analyst": analyst,
        "notes": notes,
        "decided_at": _now(),
        "reinvestigate": reinvestigate,
    }
    update = {
        "human_decision": human,
        "trace": [_event(state, "human_decision", {
            "decision": choice, "analyst": analyst, "reinvestigate": reinvestigate,
        })],
    }

    if reinvestigate:
        update.update({
            "analyst_feedback": [{"analyst": analyst, "notes": notes, "at": human["decided_at"]}],
            "reinvestigation_count": count + 1,
            "draft_count": 0,
        })
        update["trace"].append(_event(state, "reinvestigation_requested", {"pass": count + 2}))

    return update


@agent_node("finalize")
def finalize(state: InvestigationState) -> dict:
    """Record the human decision and run the (simulated) approved action."""
    human = state.get("human_decision") or {}
    report = state.get("report") or {}
    action = report.get("action_code") if report.get("action_code") in RECOMMENDATION_CODES else None

    execution = None
    if action is None:
        approval = {
            "status": "NOT_REQUESTED",
            "error": "No valid agent recommendation to approve.",
            "analyst_decision": human.get("decision"),
            "decided_by": human.get("analyst"),
        }
    else:
        approval = decide_approval(
            request_approval(state["alert_id"], state["customer_id"], action),
            human.get("decision"),
            human.get("analyst", ""),
        )
        if approval.get("status") == "APPROVED":
            execution = execute_approved_action(approval)

    approval = {**approval, "analyst_notes": human.get("notes", "")}

    return {
        "approval": approval,
        "execution": execution,
        "trace": [_event(state, "investigation_completed", {
            "final_status": approval.get("status"),
            "action": action,
            "drafts": state.get("draft_count"),
            "passes": (state.get("reinvestigation_count") or 0) + 1,
        })],
    }


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

def route_after_intake(state: InvestigationState) -> str:
    return "end" if state.get("error") else "supervisor"


def route_to_specialists(state: InvestigationState) -> list[str]:
    return list((state.get("plan") or {}).get("specialists") or MANDATORY_SPECIALISTS)


def route_after_policy(state: InvestigationState) -> str:
    return "end" if state.get("error") else "report_writer"


def route_after_review(state: InvestigationState) -> str:
    review = state.get("review") or {}
    return "human_review" if review.get("final") else "report_writer"


def route_after_human(state: InvestigationState) -> str:
    return "supervisor" if (state.get("human_decision") or {}).get("reinvestigate") else "finalize"


# ---------------------------------------------------------------------------
# Review checks and rendering
# ---------------------------------------------------------------------------

def deterministic_review(state: InvestigationState) -> list[str]:
    """Hard rules the report must satisfy before reaching a human."""
    report = state.get("report") or {}
    issues = []

    action = report.get("action_code")
    if action not in RECOMMENDATION_CODES:
        issues.append(f"Invalid action_code '{action}'. Use one of {sorted(RECOMMENDATION_CODES)}.")
    elif ACTION_KEYWORDS[action] not in str(report.get("recommended_action", "")).lower():
        issues.append(
            f"recommended_action '{report.get('recommended_action')}' does not match action_code '{action}'."
        )

    if report.get("risk_level") not in RISK_LEVELS:
        issues.append(f"Invalid risk_level '{report.get('risk_level')}'. Use High, Medium or Low.")

    if action == "close_alert" and report.get("risk_level") == "High":
        issues.append("Closure recommended despite High risk level - inconsistent.")

    retrieved = {p["policy_id"] for p in state.get("retrieved_policies") or []}
    cited = report.get("cited_policy_ids") or []
    if not cited:
        issues.append("No policy cited. Cite the retrieved policies that support the recommendation.")
    unknown = [c for c in cited if c not in retrieved]
    if unknown:
        issues.append(
            f"Cited policies {unknown} were not retrieved. Only cite {sorted(retrieved)}."
        )

    screening = (state.get("tool_results") or {}).get("screen_counterparties") or {}
    if action == "close_alert" and screening.get("screening_status") == "POTENTIAL_MATCH":
        issues.append(
            "Closure recommended with an unresolved potential screening match (POL-007)."
        )

    if not report.get("summary_points"):
        issues.append("Investigation summary is empty.")

    return issues


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[float]:
    values = []
    for match in _NUMBER.findall(text):
        try:
            values.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return values


def unverified_figures(state: InvestigationState) -> list[str]:
    """Large figures in the report that do not appear in the evidence (warning only)."""
    evidence = _numbers(_json(state.get("tool_results")) + _json(state.get("alert")))
    report_text = _json({
        k: v for k, v in (state.get("report") or {}).items() if k != "cited_policy_ids"
    })
    flagged = []
    for value in _numbers(report_text):
        if value < 1000:
            continue
        if not any(abs(value - e) <= max(1.0, 0.005 * e) for e in evidence):
            flagged.append(f"{value:,.0f}")
    return sorted(set(flagged))


def _bullets(items) -> str:
    return "\n".join(f"- {item}" for item in items or []) or "- None stated"


def render_report_markdown(report: dict) -> str:
    """Render the structured report; keeps the ACTION_CODE line for compatibility."""
    return (
        "### 1. Investigation Summary\n"
        f"{_bullets(report.get('summary_points'))}\n\n"
        "### 2. Risk Assessment\n"
        f"**Indicative concern level:** {report.get('risk_level', 'Unknown')} "
        f"(confidence: {report.get('confidence', 'n/a')})\n\n"
        f"{_bullets(report.get('risk_points'))}\n\n"
        "**Plausible legitimate explanations**\n\n"
        f"{_bullets(report.get('legitimate_explanations'))}\n\n"
        "### 3. Recommended Action\n"
        f"**{report.get('recommended_action', 'No recommendation')}**\n\n"
        f"{_bullets(report.get('justification_points'))}\n\n"
        "**Missing evidence**\n\n"
        f"{_bullets(report.get('missing_evidence'))}\n\n"
        f"**Policy references:** {', '.join(report.get('cited_policy_ids') or []) or 'None'}\n\n"
        f"ACTION_CODE: {report.get('action_code', '')}"
    )
