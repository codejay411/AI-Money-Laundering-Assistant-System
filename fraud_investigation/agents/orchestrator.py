
import time
import json
import re
from datetime import datetime, timezone
from fraud_investigation.agents.investigator import SYSTEM_INSTRUCTION
import uuid
from fraud_investigation.rag.policy_retriever import (
    search_investigation_and_disposition_policies
)

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from fraud_investigation.observability.telemetry import get_tracer

from fraud_investigation.governance.guardrails import (
    validate_investigation,
    validate_policy_search,
    sanitize_trace,
)

from llm import DEFAULT_MODEL, get_client
from fraud_investigation.tools.transaction_analysis import analyze_transactions


# Declare the tools' interfaces (OpenAI-compatible function calling on Groq)
ANALYSIS_TOOL = {
    "type": "function",
    "function": {
        "name": "analyze_transactions",
        "description": (
            "Retrieve historical transaction behaviour and analyse "
            "transactions associated with a specific AML alert."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "alert_id": {"type": "string"},
            },
            "required": ["customer_id", "alert_id"],
        },
    },
}


POLICY_TOOL = {
    "type": "function",
    "function": {
        "name": "search_aml_policy",
        "description": (
            "Search AML policies relevant to suspicious transaction patterns, "
            "including rapid movement of funds, structuring, unusual transaction "
            "volumes, international transfers, customer due diligence, "
            "investigation procedures, and escalation requirements. "
            "Generate a focused query based on the specific alert and "
            "available transaction evidence."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language policy search query",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of policy sections to retrieve (1-6)",
                },
            },
            "required": ["query"],
        },
    },
}


tracer = get_tracer()

def _run_investigation_impl(customer_id: str, alert_id: str) -> dict:
    """Multi-tool AML investigation with controlled execution and tracing."""

    validation = validate_investigation(customer_id, alert_id)

    if "error" in validation:
        return {
            "error": validation["error"],
            "trace": [{
                "event": "guardrail_blocked",
                "details": {"reason": validation["error"]}
            }]
        }    


    trace_id = str(uuid.uuid4())
    trace = []
    started = time.perf_counter()
    analysis = None
    retrieved_policies = []
    policy_diagnostics = None

    def log_event(event: str, details: dict):
        trace.append({
            "trace_id": trace_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "details": sanitize_trace(details),
        })

    system_instruction = (
        SYSTEM_INSTRUCTION
        + "\nInvestigate the AML alert using available tools. "
        "First obtain transaction evidence and identify the specific "
        "suspicious patterns. Then formulate focused AML policy search "
        "queries using those findings. Retrieve policies relevant to "
        "the observed behaviour, not just generic escalation procedures. "
        "Use policy evidence to support the final assessment and cite "
        "retrieved policy IDs. Never invent evidence or policy references."
    )

    messages = [{"role": "system", "content": system_instruction}]

    def chat(span_name: str):
        with tracer.start_as_current_span(span_name):
            completion = get_client().chat.completions.create(
                model=DEFAULT_MODEL,
                messages=messages,
                tools=[ANALYSIS_TOOL, POLICY_TOOL],
                tool_choice="auto",
                temperature=0.2,
                max_completion_tokens=4096,
            )
        message = completion.choices[0].message
        # Keep the assistant turn (including tool calls) in the history.
        entry = {"role": "assistant", "content": message.content or ""}
        if message.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in message.tool_calls
            ]
        messages.append(entry)
        return message

    log_event("investigation_started", {
        "customer_id": customer_id,
        "alert_id": alert_id
    })

    try:
        messages.append({
            "role": "user",
            "content": (
                f"Investigate AML alert {alert_id} for customer {customer_id}. "
                "Prepare a concise, evidence-grounded investigation report."
            ),
        })
        response = chat("llm.initial_investigation")

        # Allow multiple tool-calling rounds
        for round_number in range(1, 7):
            calls = response.tool_calls or []

            if not calls:
                if analysis is None:
                    return {
                        "error": "Investigation completed without transaction evidence.",
                        "trace": trace
                    }

                log_event("investigation_completed", {
                    "total_duration_ms": round(
                        (time.perf_counter() - started) * 1000, 2
                    ),
                    "tool_rounds": round_number - 1
                })

                report = response.content or "No report generated."
                recommended_action = extract_recommendation(report)
                
                return {
                    "report": report,
                    "recommended_action": recommended_action,
                    "analysis": analysis,
                    "retrieved_policies": retrieved_policies,
                    "policy_diagnostics": policy_diagnostics,
                    "trace": trace,
                    "trace_id": trace_id,
                }

            tool_response_count = 0

            for call in calls:
                tool_name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be an object")
                except (json.JSONDecodeError, ValueError):
                    args = {"_invalid_arguments": call.function.arguments}

                log_event("tool_requested", {
                    "tool": tool_name,
                    "arguments": args,
                    "round": round_number
                })

                tool_started = time.perf_counter()

                if tool_name == "analyze_transactions":
                    if args != {
                        "customer_id": customer_id,
                        "alert_id": alert_id
                    }:
                        result = {"error": "Invalid customer or alert arguments"}
                    else:
                        with tracer.start_as_current_span("tool.analyze_transactions") as span:
                            span.set_attribute("tool.name", "analyze_transactions")
                            result = analyze_transactions(customer_id, alert_id)
                            span.set_attribute("tool.success", "error" not in result)


                        if "error" not in result:
                            analysis = result

                elif tool_name == "search_aml_policy":
                    query = args.get("query", "")
                    top_k = args.get("top_k", 3)


                    validation = validate_policy_search(query, top_k)

                    if "error" in validation:
                        result = {"error": validation["error"]}

                        log_event("guardrail_blocked", {
                            "tool": "search_aml_policy",
                            "reason": validation["error"]
                        })

                    else:
                        with tracer.start_as_current_span("tool.search_aml_policy") as span:
                            span.set_attribute("tool.name", "search_aml_policy")
                            span.set_attribute("rag.top_k", top_k)

                            result = search_investigation_and_disposition_policies(investigation_query=query, top_k=top_k)
                            span.set_attribute("tool.success", "error" not in result)

                        if "error" not in result:
                            retrieved_policies.extend(result["results"])
                            policy_diagnostics = result

                else:
                    result = {"error": "Tool not permitted"}

                log_event("tool_completed", {
                    "tool": tool_name,
                    "duration_ms": round(
                        (time.perf_counter() - tool_started) * 1000, 2
                    ),
                    "success": "error" not in result,
                    "result_summary": (
                        list(result.keys()) if isinstance(result, dict) else []
                    )
                })

                log_event("preparing_tool_response", {
                    "tool": tool_name
                })

                safe_result = json.loads(
                    json.dumps(result, default=str)
                )

                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps({"result": safe_result}),
                })
                tool_response_count += 1

            log_event("sending_tool_responses", {
                "count": tool_response_count
            })

            response = chat("llm.process_tool_results")

            log_event("llm_response_received", {
                "round": round_number
            })                

                

        return {
            "error": "Maximum tool-calling rounds exceeded.",
            "trace": trace
        }

    except Exception as exc:
        import traceback

        error_details = traceback.format_exc()
        
        log_event("investigation_failed", {
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": error_details
        })
        return {
            "error": f"{type(exc).__name__}: {exc}",
            "trace": trace
        }



def run_investigation(customer_id: str, alert_id: str) -> dict:
    """Run an AML investigation inside an OpenTelemetry root span."""

    with tracer.start_as_current_span("aml.investigation") as span:
        span.set_attribute("agent.type", "aml_investigator")

        try:
            result = _run_investigation_impl(customer_id, alert_id)

            if "error" in result:
                span.set_status(
                    Status(StatusCode.ERROR, "Investigation failed")
                )
            else:
                span.set_attribute("agent.completed", True)

            return result

        except Exception:
            span.set_status(
                Status(StatusCode.ERROR, "Unexpected investigation error")
            )
            raise


RECOMMENDATION_CODES = {
    "escalate_case",
    "request_information",
    "close_alert",
}

def extract_recommendation(report: str) -> str | None:
    matches = re.findall(
        r"(?m)^\s*ACTION_CODE:\s*([a-z_]+)\s*$",
        report,
    )

    if len(matches) != 1:
        return None

    action = matches[0]

    return action if action in RECOMMENDATION_CODES else None
