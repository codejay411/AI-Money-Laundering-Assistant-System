"""Shared graph state and the structured-output schemas each agent returns."""

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


def merge_dicts(left: dict | None, right: dict | None) -> dict:
    """Reducer so parallel specialists can each add their own keys."""
    return {**(left or {}), **(right or {})}


class InvestigationState(TypedDict, total=False):
    # Inputs
    customer_id: str
    alert_id: str
    trace_id: str

    # Intake
    alert: dict
    customer: dict
    error: str | None

    # Supervisor
    plan: dict
    plan_history: Annotated[list, operator.add]

    # Specialists (written in parallel, merged by key)
    tool_results: Annotated[dict, merge_dicts]
    findings: Annotated[dict, merge_dicts]

    # Policy agent
    policy_query: str
    policy_diagnostics: dict
    retrieved_policies: list

    # Writer / reviewer loop
    report: dict
    report_markdown: str
    draft_count: int
    review: dict
    review_history: Annotated[list, operator.add]

    # Human in the loop
    analyst_feedback: Annotated[list, operator.add]
    reinvestigation_count: int
    human_decision: dict
    approval: dict
    execution: dict

    # Audit trail
    trace: Annotated[list, operator.add]


# ---------------------------------------------------------------------------
# Structured outputs (Groq json_schema)
# ---------------------------------------------------------------------------

class SupervisorPlan(BaseModel):
    specialists: list[str] = Field(
        description="Specialist agent names to dispatch for this alert."
    )
    rationale: str = Field(description="Why these specialists were chosen.")
    focus_questions: list[str] = Field(
        description="Specific questions the specialists should answer."
    )


class Indicator(BaseModel):
    indicator: str
    evidence: str = Field(description="Exact figures or facts from tool output.")
    significance: str = Field(description="High, Medium or Low.")


class SpecialistFindings(BaseModel):
    summary: str
    indicators: list[Indicator]
    mitigating_factors: list[str]
    open_questions: list[str]


class PolicyQuery(BaseModel):
    query: str = Field(description="Focused policy search query, max 300 characters.")
    rationale: str


class InvestigationReport(BaseModel):
    summary_points: list[str]
    risk_level: str = Field(description="High, Medium or Low.")
    risk_points: list[str]
    legitimate_explanations: list[str]
    recommended_action: str = Field(
        description="Escalate for investigation | Request additional information | Recommend closure"
    )
    action_code: str = Field(
        description="escalate_case | request_information | close_alert"
    )
    justification_points: list[str]
    missing_evidence: list[str]
    cited_policy_ids: list[str] = Field(
        description="Only policy IDs that appear in the retrieved policies."
    )
    confidence: str = Field(description="High, Medium or Low.")


class CriticVerdict(BaseModel):
    approved: bool
    issues: list[str]
    revision_instructions: str
