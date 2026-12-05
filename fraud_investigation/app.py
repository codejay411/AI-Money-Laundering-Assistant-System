import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow imports from the project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fraud_investigation.evals.dashboard import show_evaluation_dashboard  # noqa: E402
from fraud_investigation.evals.eval_store import (  # noqa: E402
    load_judge_result,
    save_judge_result,
)
from fraud_investigation.evals.llm_judge import evaluate_investigation  # noqa: E402
from fraud_investigation.evals.record_evaluation import record_investigation  # noqa: E402
from fraud_investigation.graph.nodes import SPECIALISTS  # noqa: E402
from fraud_investigation.graph.workflow import (  # noqa: E402
    get_investigation,
    graph_dot,
    resume_investigation,
    start_investigation,
)
from fraud_investigation.observability.telemetry import configure_telemetry  # noqa: E402

configure_telemetry()

DATA_DIR = Path(__file__).resolve().parent / "data"

st.set_page_config(
    page_title="AML Investigation Copilot",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 AML Investigation Copilot")
st.caption(
    "LangGraph multi-agent investigation | Human-in-the-loop | "
    "Synthetic demonstration data"
)

alerts = pd.read_csv(DATA_DIR / "alerts.csv")
customers = pd.read_csv(DATA_DIR / "customers.csv")


# ---------------------------------------------------------------------------
# Alert selection
# ---------------------------------------------------------------------------

alert_id = st.selectbox("Select AML Alert", alerts["alert_id"].tolist())

alert = alerts[alerts["alert_id"] == alert_id].iloc[0]
customer_id = alert["customer_id"]
customer = customers[customers["customer_id"] == customer_id].iloc[0]
thread_key = f"thread_{alert_id}"

st.subheader("Alert & Customer Details")
col1, col2, col3 = st.columns(3)
col1.metric("Alert Severity", alert["alert_severity"])
col2.metric("Customer", customer["customer_name"])
col3.metric("KYC Risk Rating", customer["kyc_risk_rating"])

st.write("**Alert description:**", alert["alert_description"])
st.write("**Customer type:**", customer["customer_type"])
st.write("**Occupation:**", customer["occupation"])

if st.button("🔍 Investigate Alert", type="primary"):
    with st.spinner(
        "Supervisor planning → specialists investigating in parallel → "
        "policy research → drafting and review..."
    ):
        agent_result = start_investigation(customer_id, alert_id)

    st.session_state[thread_key] = agent_result.get("thread_id")
    st.session_state["latest_investigation"] = agent_result
    st.session_state["latest_alert_id"] = alert_id

    evaluation_record = record_investigation(customer_id, alert_id, agent_result)
    st.session_state["latest_run_id"] = evaluation_record["run_id"]


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def show_workflow(result: dict):
    current = "human_review" if result["status"] == "awaiting_human_review" else None
    st.graphviz_chart(graph_dot(result.get("visited_nodes"), current), width="stretch")
    st.caption(
        "Green: agents that ran · Amber: waiting for you · "
        "Dashed: revision and re-investigation loops"
    )


def show_plan(result: dict):
    for plan in result.get("plan_history", []):
        title = f"Pass {plan['pass']}: dispatched {len(plan['specialists'])} specialist(s)"
        with st.expander(title, expanded=plan is result["plan_history"][-1]):
            st.write(
                "**Specialists:**",
                ", ".join(SPECIALISTS[s]["label"] for s in plan["specialists"]),
            )
            st.write("**Rationale:**", plan.get("rationale", ""))
            if plan.get("focus_questions"):
                st.markdown("**Focus questions**")
                for q in plan["focus_questions"]:
                    st.markdown(f"- {q}")
            dropped = [s for s in plan.get("requested", []) if s not in plan["specialists"]]
            if dropped:
                st.warning(f"Guardrail removed non-allowlisted specialists: {dropped}")

    for fb in result.get("analyst_feedback", []):
        st.info(f"Analyst feedback ({fb['analyst']}): {fb['notes']}")


def show_findings(result: dict):
    findings = result.get("findings") or {}
    tool_results = result.get("tool_results") or {}
    names = [n for n in SPECIALISTS if n in findings]
    if not names:
        st.info("No specialist findings.")
        return

    for tab, name in zip(st.tabs([SPECIALISTS[n]["label"] for n in names]), names):
        with tab:
            f = findings[name]
            if "error" in f:
                st.error(f["error"])
                continue
            st.write(f.get("summary", ""))
            if f.get("indicators"):
                st.dataframe(pd.DataFrame(f["indicators"]), hide_index=True, width="stretch")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Mitigating factors**")
                for m in f.get("mitigating_factors") or ["None identified"]:
                    st.markdown(f"- {m}")
            with c2:
                st.markdown("**Open questions**")
                for q in f.get("open_questions") or ["None"]:
                    st.markdown(f"- {q}")
            with st.expander("Raw tool output"):
                st.json({t: tool_results.get(t) for t in SPECIALISTS[name]["tools"]})


def show_transaction_analysis(analysis: dict):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Monthly Credit", f"₹{analysis['historical_avg_monthly_credit']:,.0f}")
    c2.metric("Alert Credit", f"₹{analysis['alert_total_credit']:,.0f}")
    c3.metric("Avg Monthly Debit", f"₹{analysis['historical_avg_monthly_debit']:,.0f}")
    c4.metric("Alert Debit", f"₹{analysis['alert_total_debit']:,.0f}")

    st.write("**Credit / Historical Median:**", analysis["credit_to_median_ratio"])
    st.write("**Debit / Historical Median:**", analysis["debit_to_median_ratio"])
    st.write("**New Counterparties:**", analysis.get("new_counterparties", []))
    st.write("**International Transfers:**", analysis.get("international_transfer_count", 0))

    movements = analysis.get("rapid_fund_movements", [])
    st.markdown("**Rapid Fund Movements**")
    if movements:
        st.dataframe(pd.DataFrame(movements), width="stretch")
    else:
        st.info("No rapid fund movements detected.")

    st.markdown("**Alert-Triggering Transactions**")
    st.dataframe(pd.DataFrame(analysis["triggering_transactions"]), width="stretch")


def show_policy_retrieval(diagnostics: dict | None):
    if not diagnostics:
        st.info("No AML policies retrieved for this investigation.")
        return

    st.caption(f"Policy agent's query: {diagnostics.get('query')}")
    if diagnostics.get("rationale"):
        st.caption(f"Why: {diagnostics['rationale']}")

    for search_type, heading in [
        ("investigation_search", "Investigation Policy Search"),
        ("disposition_search", "Disposition Policy Search"),
    ]:
        search = diagnostics[search_type]
        st.markdown(f"#### {heading}")
        st.caption(f"Search query: {search['query']}")
        col1, col2, col3 = st.columns(3)
        for col, key, label in [
            (col1, "bm25_ranking", "BM25 Keyword Search"),
            (col2, "semantic_ranking", "ChromaDB Semantic Search"),
            (col3, "rrf_ranking", "Final RRF Ranking"),
        ]:
            with col:
                st.markdown(f"**{label}**")
                st.dataframe(pd.DataFrame(search[key]), hide_index=True, width="stretch")

    st.markdown("**Combined Retrieved AML Policy Evidence**")
    for policy in diagnostics["results"]:
        with st.expander(f"{policy['policy_id']} | RRF: {policy['rrf_score']:.5f}"):
            st.markdown(policy["content"])


def show_review(result: dict):
    review = result.get("review") or {}
    drafts = result.get("draft_count", 0)

    if review.get("approved"):
        st.success(f"Reviewer approved draft {drafts}.")
    else:
        st.error(
            f"Reviewer did not approve after {drafts} draft(s). "
            "Unresolved issues are passed to you below."
        )

    if review.get("unverified_figures"):
        st.warning(
            "Figures not found in the evidence (check before relying on them): "
            + ", ".join(review["unverified_figures"])
        )

    with st.expander(f"Revision history ({len(result.get('review_history', []))} review(s))"):
        for r in result.get("review_history", []):
            status = "✅ approved" if r["approved"] else "↩️ sent back"
            st.markdown(f"**Draft {r['draft']}** · {status} · action `{r.get('action_code')}`")
            for issue in r.get("deterministic_issues", []):
                st.markdown(f"- 🛑 Rule check: {issue}")
            for issue in r.get("critic_issues", []):
                st.markdown(f"- 🧐 Critic: {issue}")
            if r.get("revision_instructions") and not r["approved"]:
                st.caption(f"Instructions: {r['revision_instructions']}")


def show_human_review(result: dict):
    pending = result.get("pending_review")
    action = result.get("recommended_action")

    st.write("**Agent recommended action:**", action or "No valid recommendation generated")
    st.write("**Indicative risk level:**", (result.get("structured_report") or {}).get("risk_level"))

    if result["status"] == "awaiting_human_review":
        st.caption(
            "The LangGraph run is paused at an interrupt and resumes on your decision. "
            "All actions are simulated."
        )
        if pending and pending.get("unresolved_issues"):
            st.warning("Unresolved reviewer issues:\n\n" + "\n".join(
                f"- {i}" for i in pending["unresolved_issues"]
            ))

        analyst = st.text_input("Analyst ID", value="analyst_demo", key=f"analyst_{alert_id}")
        remaining = pending.get("reinvestigations_remaining", 0) if pending else 0
        notes = st.text_area(
            "Notes / instructions for the agents",
            key=f"notes_{alert_id}",
            placeholder=(
                "For 'Request further review', tell the agents what to look into. "
                f"Re-investigations remaining: {remaining}"
            ),
        )

        c1, c2, c3 = st.columns(3)
        decision = None
        if c1.button("Approve", key=f"approve_{alert_id}", disabled=action is None, type="primary"):
            decision = "APPROVED"
        if c2.button("Reject", key=f"reject_{alert_id}"):
            decision = "REJECTED"
        if c3.button("Request Further Review", key=f"review_{alert_id}"):
            decision = "FURTHER_REVIEW"

        if decision:
            with st.spinner("Resuming the agent graph..."):
                resumed = resume_investigation(result["thread_id"], decision, analyst, notes)
            if "error" in resumed and resumed.get("status") == "error" and not resumed.get("alert"):
                st.error(resumed["error"])
            else:
                st.session_state["latest_investigation"] = resumed
                st.rerun()
        return

    approval = result.get("approval") or {}
    execution = result.get("execution")
    st.write("**Final status:**", approval.get("status"))
    if execution:
        st.success(f"Simulated action completed: {execution['action']} ({execution['status']})")
    elif approval.get("status") == "REJECTED":
        st.info("Analyst rejected the recommendation. No action executed.")
    elif approval.get("status") == "FURTHER_REVIEW":
        st.info("Referred for further manual review. No action executed.")

    with st.expander("Approval Audit Record"):
        st.json({"approval": approval, "execution": execution})


# ---------------------------------------------------------------------------
# Investigation results
# ---------------------------------------------------------------------------

thread_id = st.session_state.get(thread_key)

if thread_id:
    result = get_investigation(thread_id)

    st.divider()
    st.subheader("Multi-Agent Workflow")
    show_workflow(result)

    if result["status"] == "error":
        st.error(result["error"])
        with st.expander("🔍 Error Diagnostics", expanded=True):
            st.json(result.get("trace", []))
    else:
        st.subheader("Supervisor Plan")
        show_plan(result)

        st.divider()
        st.subheader("Specialist Findings")
        show_findings(result)

        if result.get("analysis"):
            st.divider()
            st.subheader("Transaction Behaviour Analysis")
            show_transaction_analysis(result["analysis"])

        st.divider()
        st.subheader("AML Policy Retrieval")
        show_policy_retrieval(result.get("policy_diagnostics"))

        st.divider()
        st.subheader("AI Investigation Assessment")
        show_review(result)
        st.markdown(result.get("report") or "No report generated.")

        st.divider()
        st.subheader("Human-in-the-Loop Decision")
        show_human_review(result)

        with st.expander("🔍 Execution Trace"):
            st.json(result.get("trace", []))


with st.expander("Agent Evaluation Dashboard", expanded=False):
    show_evaluation_dashboard()


# ---------------------------------------------------------------------------
# LLM-as-a-judge
# ---------------------------------------------------------------------------

st.divider()
st.subheader("LLM-as-a-Judge Evaluation")

latest = st.session_state.get("latest_investigation")
run_id = st.session_state.get("latest_run_id")

if latest and run_id and "error" not in latest and latest.get("report"):
    st.caption(f"Investigation Run ID: {run_id}")
    saved_judgement = load_judge_result(run_id)

    if saved_judgement is None:
        if st.button("Run LLM Judge", key=f"judge_{run_id}"):
            with st.spinner("Evaluating investigation quality..."):
                try:
                    judgement = evaluate_investigation(
                        report=latest["report"],
                        analysis=latest["analysis"],
                        policies=latest["retrieved_policies"],
                    )
                    save_judge_result(run_id, judgement)
                    st.success("Evaluation completed and saved.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Judge evaluation failed: {exc}")
    else:
        col1, col2 = st.columns(2)
        col1.metric("Groundedness", f"{saved_judgement['groundedness_score']:.1%}")
        col2.metric("Decision Quality", f"{saved_judgement['decision_quality_score']:.1%}")
        st.write("**Recommended Decision:**", saved_judgement["recommended_decision"])
        st.write("**Decision Assessment:**", saved_judgement["decision_explanation"])
        with st.expander("Claim-Level Evaluation"):
            st.dataframe(saved_judgement["claims"], width="stretch", hide_index=True)
else:
    st.info("Run an investigation to enable LLM-as-a-Judge.")
