"""Build the LangGraph workflow and expose start / resume / inspect helpers."""

import threading
import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from opentelemetry.trace import Status, StatusCode

from fraud_investigation.governance.guardrails import validate_investigation
from fraud_investigation.graph import nodes
from fraud_investigation.graph.state import InvestigationState
from fraud_investigation.observability.telemetry import get_tracer

tracer = get_tracer()

AGENT_NODES = [
    "intake", "supervisor", *nodes.SPECIALISTS, "policy_agent",
    "report_writer", "reviewer", "human_review", "finalize",
]


def build_graph(checkpointer=None):
    """Compile the multi-agent investigation graph."""
    graph = StateGraph(InvestigationState)

    graph.add_node("intake", nodes.intake)
    graph.add_node("supervisor", nodes.supervisor)
    for name in nodes.SPECIALISTS:
        graph.add_node(name, nodes.make_specialist(name))
    graph.add_node("policy_agent", nodes.policy_agent)
    graph.add_node("report_writer", nodes.report_writer)
    graph.add_node("reviewer", nodes.reviewer)
    graph.add_node("human_review", nodes.human_review)
    graph.add_node("finalize", nodes.finalize)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake", nodes.route_after_intake, {"supervisor": "supervisor", "end": END}
    )
    # Fan out: the supervisor's plan decides which specialists run in parallel.
    graph.add_conditional_edges(
        "supervisor", nodes.route_to_specialists, list(nodes.SPECIALISTS)
    )
    # Fan in: policy_agent runs once all dispatched specialists finish.
    for name in nodes.SPECIALISTS:
        graph.add_edge(name, "policy_agent")
    graph.add_conditional_edges(
        "policy_agent", nodes.route_after_policy,
        {"report_writer": "report_writer", "end": END},
    )
    graph.add_edge("report_writer", "reviewer")
    graph.add_conditional_edges(
        "reviewer", nodes.route_after_review,
        {"report_writer": "report_writer", "human_review": "human_review"},
    )
    graph.add_conditional_edges(
        "human_review", nodes.route_after_human,
        {"supervisor": "supervisor", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver())


_graph = None
_graph_lock = threading.Lock()


def get_graph():
    """Process-wide compiled graph; its checkpointer survives Streamlit reruns."""
    global _graph
    with _graph_lock:
        if _graph is None:
            _graph = build_graph()
    return _graph


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}


def _invoke(payload, thread_id: str, span_name: str) -> dict | None:
    """Run the graph inside a root span; return an error dict on failure."""
    with tracer.start_as_current_span(span_name) as span:
        span.set_attribute("agent.type", "aml_langgraph_multi_agent")
        span.set_attribute("langgraph.thread_id", thread_id)
        try:
            get_graph().invoke(payload, _config(thread_id))
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            span.record_exception(exc)
            return {"error": f"{type(exc).__name__}: {exc}"}
    return None


def start_investigation(customer_id: str, alert_id: str) -> dict:
    """Run the graph until it pauses for human review (or fails)."""
    validation = validate_investigation(customer_id, alert_id)
    if "error" in validation:
        return {
            "error": validation["error"],
            "status": "error",
            "trace": [{"event": "guardrail_blocked", "details": {"reason": validation["error"]}}],
        }

    thread_id = str(uuid.uuid4())
    failure = _invoke(
        {"customer_id": customer_id, "alert_id": alert_id, "trace_id": thread_id},
        thread_id,
        "aml.investigation",
    )
    return get_investigation(thread_id, failure)


def resume_investigation(thread_id: str, decision: str, analyst: str, notes: str = "") -> dict:
    """Resume a paused investigation with the analyst's decision."""
    if decision not in nodes.HUMAN_DECISIONS:
        return {"error": f"Invalid decision '{decision}'.", "status": "error", "thread_id": thread_id}
    if not str(analyst or "").strip():
        return {"error": "Analyst identity required.", "status": "error", "thread_id": thread_id}

    current = get_investigation(thread_id)
    if current.get("status") != "awaiting_human_review":
        return {"error": "Investigation is not awaiting human review.", "status": "error", "thread_id": thread_id}

    failure = _invoke(
        Command(resume={"decision": decision, "analyst": analyst, "notes": notes}),
        thread_id,
        "aml.human_decision",
    )
    return get_investigation(thread_id, failure)


def get_investigation(thread_id: str, failure: dict | None = None) -> dict:
    """Snapshot of a thread in the result shape the UI and evals expect."""
    snapshot = get_graph().get_state(_config(thread_id))
    values = snapshot.values or {}
    interrupts = [i.value for task in snapshot.tasks for i in task.interrupts]

    error = (failure or {}).get("error") or values.get("error")
    if error:
        status = "error"
    elif interrupts:
        status = "awaiting_human_review"
    elif snapshot.next:
        status = "in_progress"
    else:
        status = "completed"

    report = values.get("report") or {}
    trace = list(values.get("trace") or [])
    if failure:
        trace.append({"trace_id": thread_id, "event": "investigation_failed", "details": failure})

    result = {
        "thread_id": thread_id,
        "trace_id": thread_id,
        "status": status,
        "pending_review": interrupts[0] if interrupts else None,
        "alert": values.get("alert"),
        "customer": values.get("customer"),
        "plan": values.get("plan"),
        "plan_history": values.get("plan_history") or [],
        "findings": values.get("findings") or {},
        "tool_results": values.get("tool_results") or {},
        "analysis": (values.get("tool_results") or {}).get("analyze_transactions"),
        "policy_diagnostics": values.get("policy_diagnostics"),
        "retrieved_policies": values.get("retrieved_policies") or [],
        "structured_report": report,
        "report": values.get("report_markdown"),
        "recommended_action": (
            report.get("action_code")
            if report.get("action_code") in nodes.RECOMMENDATION_CODES else None
        ),
        "review": values.get("review"),
        "review_history": values.get("review_history") or [],
        "draft_count": values.get("draft_count") or 0,
        "reinvestigation_count": values.get("reinvestigation_count") or 0,
        "analyst_feedback": values.get("analyst_feedback") or [],
        "human_decision": values.get("human_decision"),
        "approval": values.get("approval"),
        "execution": values.get("execution"),
        "visited_nodes": sorted({
            e["details"].get("agent") for e in trace
            if e.get("event") == "agent_completed" and e.get("details")
        } - {None}),
        "trace": trace,
    }
    if error:
        result["error"] = error
    return result


def graph_dot(visited: list[str] | None = None, current: str | None = None) -> str:
    """Graphviz DOT of the agent graph, highlighting nodes that ran."""
    visited = set(visited or [])
    labels = {
        "intake": "Intake &\nGuardrails",
        "supervisor": "Supervisor\n(planner)",
        **{k: v["label"] for k, v in nodes.SPECIALISTS.items()},
        "policy_agent": "Policy Agent\n(hybrid RAG)",
        "report_writer": "Report Writer",
        "reviewer": "Reviewer\n(critic)",
        "human_review": "Human Review\n(interrupt)",
        "finalize": "Finalize &\nAudit",
    }

    def node(name):
        if name == current:
            style = 'style="filled,bold", fillcolor="#fde68a", color="#b45309"'
        elif name in visited:
            style = 'style=filled, fillcolor="#bbf7d0", color="#15803d"'
        else:
            style = 'style=filled, fillcolor="#f1f5f9", color="#94a3b8"'
        label = labels[name].replace("\n", "\\n")
        return f'"{name}" [label="{label}", shape=box, {style}];'

    lines = [
        "digraph G {",
        "rankdir=LR; node [fontname=Helvetica, fontsize=10]; edge [color=\"#64748b\"];",
        *[node(n) for n in AGENT_NODES],
        '"intake" -> "supervisor";',
        *[f'"supervisor" -> "{s}"; "{s}" -> "policy_agent";' for s in nodes.SPECIALISTS],
        '"policy_agent" -> "report_writer";',
        '"report_writer" -> "reviewer";',
        '"reviewer" -> "report_writer" [label="revise", style=dashed];',
        '"reviewer" -> "human_review";',
        '"human_review" -> "supervisor" [label="further review", style=dashed];',
        '"human_review" -> "finalize";',
        "}",
    ]
    return "\n".join(lines)
