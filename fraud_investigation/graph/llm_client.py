"""Single entry point for structured LLM calls made by graph agents (Groq).

Kept in one function so it can be traced and stubbed in tests. Retries for
429 / 5xx are handled by the Groq SDK client configured in llm.py.
"""

from pydantic import BaseModel

from fraud_investigation.observability.telemetry import get_tracer

tracer = get_tracer()


def call_structured(
    *,
    agent: str,
    system_instruction: str,
    prompt: str,
    schema: type[BaseModel],
    temperature: float = 0.2,
    max_output_tokens: int = 4096,
) -> dict:
    """Call the LLM with a JSON schema and return a validated dict."""
    from llm import DEFAULT_MODEL, generate_structured

    with tracer.start_as_current_span(f"llm.{agent}") as span:
        span.set_attribute("gen_ai.system", "groq")
        span.set_attribute("gen_ai.request.model", DEFAULT_MODEL)
        span.set_attribute("agent.name", agent)

        result = generate_structured(
            prompt=prompt,
            schema=schema,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        return result.model_dump()
