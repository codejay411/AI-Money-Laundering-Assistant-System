from fraud_investigation.graph import nodes
from fraud_investigation.graph.workflow import (
    get_graph,
    graph_dot,
    resume_investigation,
    start_investigation,
)
from fraud_investigation.tools.specialist_tools import (
    analyze_counterparties,
    get_customer_profile,
    screen_counterparties,
)


# --- Deterministic specialist tools -----------------------------------------

def test_screening_statuses_differ_by_scenario():
    assert screen_counterparties("C101", "AML-001")["screening_status"] == "POTENTIAL_MATCH"
    assert screen_counterparties("C102", "AML-002")["screening_status"] == "NO_MATCH"
    assert screen_counterparties("C103", "AML-003")["screening_status"] == "WEAK_MATCH"


def test_customer_profile_and_counterparties():
    profile = get_customer_profile("C101", "AML-001")
    assert profile["kyc_risk_rating"] == "Low"
    assert profile["alert_max_single_transaction"] == 950000.0
    assert "customer_name" not in profile

    network = analyze_counterparties("C101", "AML-001")
    assert network["elevated_jurisdictions"] == ["AE"]
    assert network["pass_through_ratio"] == 0.84


def test_tools_reject_mismatched_alert():
    assert "error" in get_customer_profile("C101", "AML-002")


# --- Graph workflow ---------------------------------------------------------

def test_full_flow_pauses_for_human_then_executes(fake_llm):
    result = start_investigation("C101", "AML-001")

    assert result["status"] == "awaiting_human_review", result.get("error")
    # Bad first draft (uncited policy) was caught and revised by the reviewer loop.
    assert result["draft_count"] == 2
    assert result["review_history"][0]["approved"] is False
    assert any("POL-999" in i for i in result["review_history"][0]["deterministic_issues"])
    assert result["review"]["approved"] is True
    assert result["recommended_action"] == "escalate_case"
    assert "ACTION_CODE: escalate_case" in result["report"]
    # All four specialists ran and their tools were called.
    tools = [e["details"]["tool"] for e in result["trace"] if e["event"] == "tool_requested"]
    assert set(tools) == {
        "analyze_transactions", "get_customer_profile", "analyze_counterparties",
        "screen_counterparties", "search_aml_policy",
    }
    assert set(result["findings"]) == set(nodes.SPECIALISTS)
    assert result["pending_review"]["recommended_action"] == "escalate_case"
    assert result["approval"] is None

    done = resume_investigation(result["thread_id"], "APPROVED", "analyst_1")
    assert done["status"] == "completed"
    assert done["approval"]["status"] == "APPROVED"
    assert done["approval"]["decided_by"] == "analyst_1"
    assert done["execution"]["status"] == "SIMULATED_SUCCESS"


def test_supervisor_plan_is_allowlisted_and_mandatory_enforced(fake_llm):
    fake_llm.specialists = ["kyc_analyst", "rogue_agent"]
    result = start_investigation("C102", "AML-002")

    assert result["plan"]["specialists"] == ["transaction_analyst", "kyc_analyst"]
    events = [e for e in result["trace"] if e["event"] == "guardrail_adjusted_plan"]
    assert events and events[0]["details"]["rejected_specialists"] == ["rogue_agent"]
    assert "network_analyst" not in result["findings"]


def test_further_review_loops_back_to_supervisor_once(fake_llm):
    first = start_investigation("C103", "AML-003")
    tid = first["thread_id"]

    second = resume_investigation(tid, "FURTHER_REVIEW", "analyst_1", "Check the consultant's invoices")
    assert second["status"] == "awaiting_human_review"
    assert second["reinvestigation_count"] == 1
    assert len(second["plan_history"]) == 2
    assert second["analyst_feedback"][0]["notes"] == "Check the consultant's invoices"
    assert fake_llm.calls.count("supervisor") == 2

    # Re-investigation budget exhausted: next FURTHER_REVIEW finalizes.
    third = resume_investigation(tid, "FURTHER_REVIEW", "analyst_1", "Still unsure")
    assert third["status"] == "completed"
    assert third["approval"]["status"] == "FURTHER_REVIEW"
    assert third["execution"] is None


def test_closure_with_screening_match_is_blocked(fake_llm):
    fake_llm.first_draft_bad = False
    fake_llm.action = "close_alert"
    result = start_investigation("C101", "AML-001")

    # Every draft violates POL-007, so the writer hits the revision cap and
    # the case reaches the human flagged as unresolved.
    assert result["status"] == "awaiting_human_review"
    assert result["draft_count"] == nodes.MAX_DRAFTS
    assert result["review"]["approved"] is False
    assert result["pending_review"]["review_passed"] is False
    assert any("POL-007" in i for i in result["pending_review"]["unresolved_issues"])


def test_invalid_ids_blocked_before_graph(fake_llm):
    result = start_investigation("BAD", "AML-001")
    assert result["status"] == "error"
    assert fake_llm.calls == []


def test_resume_validation(fake_llm):
    result = start_investigation("C101", "AML-001")
    assert "error" in resume_investigation(result["thread_id"], "MAYBE", "a")
    assert "error" in resume_investigation(result["thread_id"], "APPROVED", "  ")
    resume_investigation(result["thread_id"], "REJECTED", "a")
    assert "error" in resume_investigation(result["thread_id"], "APPROVED", "a")


def test_graph_renders(fake_llm):
    assert "supervisor" in get_graph().get_graph().draw_mermaid()
    assert graph_dot(["intake"], "supervisor").startswith("digraph")
