"""Offline tests for the Groq client layer (no network, no API key)."""

import json
from types import SimpleNamespace

import httpx
import pytest
from groq import BadRequestError

import llm
from fraud_investigation.graph.state import InvestigationReport, SpecialistFindings


def _completion(content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    """Records requests and replays scripted responses (or exceptions)."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def fake_client(monkeypatch):
    def install(responses):
        client = FakeClient(responses)
        monkeypatch.setattr(llm, "_client", client)
        return client
    return install


VALID_FINDINGS = {
    "summary": "s",
    "indicators": [{"indicator": "i", "evidence": "e", "significance": "High"}],
    "mitigating_factors": [],
    "open_questions": [],
}


def test_strict_schema_requires_all_fields_and_closes_objects():
    schema = llm.strict_json_schema(SpecialistFindings)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    indicator = schema["$defs"]["Indicator"]
    assert indicator["additionalProperties"] is False
    assert set(indicator["required"]) == {"indicator", "evidence", "significance"}
    assert "title" not in json.dumps(schema)


def test_structured_uses_strict_json_schema(fake_client):
    client = fake_client([_completion(json.dumps(VALID_FINDINGS))])
    result = llm.generate_structured("p", SpecialistFindings, "sys", model="openai/gpt-oss-120b")

    assert result.indicators[0].significance == "High"
    req = client.requests[0]
    assert req["response_format"]["type"] == "json_schema"
    assert req["response_format"]["json_schema"]["strict"] is True
    assert req["reasoning_effort"] == llm.REASONING_EFFORT
    assert req["messages"][0] == {"role": "system", "content": "sys"}


def test_non_strict_model_uses_json_mode_with_schema_in_prompt(fake_client):
    client = fake_client([_completion(json.dumps(VALID_FINDINGS))])
    llm.generate_structured("p", SpecialistFindings, "sys", model="llama-3.3-70b-versatile")

    req = client.requests[0]
    assert req["response_format"] == {"type": "json_object"}
    assert "JSON schema" in req["messages"][0]["content"]
    assert "reasoning_effort" not in req


def test_strict_rejection_falls_back_to_json_mode(fake_client):
    error = BadRequestError(
        "json_validate_failed",
        response=httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com")),
        body=None,
    )
    client = fake_client([error, _completion(json.dumps(VALID_FINDINGS))])
    llm.generate_structured("p", SpecialistFindings, model="openai/gpt-oss-120b")

    assert [r["response_format"]["type"] for r in client.requests] == ["json_schema", "json_object"]


def test_invalid_output_gets_one_repair_attempt(fake_client):
    client = fake_client([_completion('{"summary": "missing fields"}'), _completion(json.dumps(VALID_FINDINGS))])
    result = llm.generate_structured("p", SpecialistFindings, model="openai/gpt-oss-120b")

    assert result.summary == "s"
    assert "previous answer was invalid" in client.requests[1]["messages"][-1]["content"]


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.setattr(llm, "_client", None)
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key")
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        llm.get_client()


def test_judge_uses_groq(fake_client):
    from fraud_investigation.evals.llm_judge import evaluate_investigation

    fake_client([_completion(json.dumps({
        "claims": [
            {"claim": "a", "supported": True, "explanation": ""},
            {"claim": "b", "supported": False, "explanation": ""},
        ],
        "recommended_decision": "escalate_case",
        "decision_quality_score": 0.8,
        "decision_explanation": "ok",
    }))])
    result = evaluate_investigation("report", {}, [])
    assert result["groundedness_score"] == 0.5
    assert result["decision_quality_score"] == 0.8


def test_report_schema_is_strict_compatible():
    schema = llm.strict_json_schema(InvestigationReport)
    assert set(schema["required"]) == set(InvestigationReport.model_fields)


def test_legacy_orchestrator_tool_loop(fake_client, monkeypatch):
    from fraud_investigation.agents import orchestrator

    monkeypatch.setattr(
        orchestrator,
        "search_investigation_and_disposition_policies",
        lambda investigation_query, top_k=3: {
            "results": [{"policy_id": "POL-002", "rrf_score": 0.1, "content": "x"}]
        },
    )

    def call(call_id, name, args):
        return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))

    client = fake_client([
        _completion(tool_calls=[call("c1", "analyze_transactions", {"customer_id": "C101", "alert_id": "AML-001"})]),
        _completion(tool_calls=[call("c2", "search_aml_policy", {"query": "rapid movement", "top_k": 3})]),
        _completion("### Report\nACTION_CODE: escalate_case"),
    ])

    result = orchestrator.run_investigation("C101", "AML-001")

    assert "error" not in result, result
    assert result["recommended_action"] == "escalate_case"
    assert result["analysis"]["alert_total_credit"] == 950000.0
    final_messages = client.requests[-1]["messages"]
    tool_messages = [m for m in final_messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2"]
