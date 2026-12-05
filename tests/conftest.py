import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FakeLLM:
    """Deterministic stand-in for the LLM, dispatched by agent name."""

    def __init__(self, specialists=None, first_draft_bad=True, action="escalate_case", critic_approves=True):
        self.specialists = specialists or [
            "transaction_analyst", "kyc_analyst", "network_analyst", "sanctions_screener",
        ]
        self.first_draft_bad = first_draft_bad
        self.action = action
        self.critic_approves = critic_approves
        self.calls = []

    def __call__(self, *, agent, system_instruction, prompt, schema, **kwargs):
        self.calls.append(agent)
        if agent == "supervisor":
            return {
                "specialists": list(self.specialists),
                "rationale": "Fake plan.",
                "focus_questions": ["Is the activity consistent with the profile?"],
            }
        if agent == "policy_agent":
            return {"query": "rapid movement of funds to new foreign beneficiary", "rationale": "Fake."}
        if agent == "report_writer":
            drafts = self.calls.count("report_writer")
            bad = self.first_draft_bad and drafts == 1
            labels = {
                "escalate_case": "Escalate for investigation",
                "request_information": "Request additional information",
                "close_alert": "Recommend closure",
            }
            return {
                "summary_points": ["Incoming credit of 950,000 followed by debit of 800,000."],
                "risk_level": "High",
                "risk_points": ["Rapid movement to a new foreign beneficiary."],
                "legitimate_explanations": ["Possible one-off asset sale."],
                "recommended_action": labels[self.action],
                "action_code": self.action,
                "justification_points": ["Multiple unexplained indicators."],
                "missing_evidence": ["Source of funds."],
                "cited_policy_ids": ["POL-999"] if bad else ["POL-002"],
                "confidence": "Medium",
            }
        if agent == "reviewer":
            return {"approved": self.critic_approves, "issues": [] if self.critic_approves else ["Weak"], "revision_instructions": ""}
        # Specialists
        return {
            "summary": f"{agent} summary",
            "indicators": [{"indicator": "Large credit", "evidence": "950000", "significance": "High"}],
            "mitigating_factors": [],
            "open_questions": ["Source of funds?"],
        }


def fake_retrieval(investigation_query, top_k=3):
    results = [
        {"policy_id": "POL-002", "rrf_score": 0.03, "content": "## POL-002: Rapid Movement of Funds"},
        {"policy_id": "POL-005", "rrf_score": 0.02, "content": "## POL-005: Escalation and Case Closure"},
    ]
    search = {"query": investigation_query, "bm25_ranking": [], "semantic_ranking": [], "rrf_ranking": [], "results": results}
    return {
        "investigation_search": search,
        "disposition_search": {**search, "query": "disposition"},
        "results": results,
        "retrieval_method": "Dual-query hybrid RAG",
    }


@pytest.fixture
def fake_llm(monkeypatch):
    from fraud_investigation.graph import llm_client, nodes, workflow

    fake = FakeLLM()
    monkeypatch.setattr(llm_client, "call_structured", fake)
    monkeypatch.setattr(nodes, "search_investigation_and_disposition_policies", fake_retrieval)
    # Fresh graph + checkpointer per test.
    monkeypatch.setattr(workflow, "_graph", None)
    return fake
