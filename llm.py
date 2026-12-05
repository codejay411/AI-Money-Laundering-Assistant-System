"""Groq LLM client shared by every agent, the legacy orchestrator and the judge.

Configure in .env:
    GROQ_API_KEY=...                         (required)
    GROQ_MODEL=openai/gpt-oss-120b           (optional)
    GROQ_REASONING_EFFORT=low|medium|high    (optional, gpt-oss models only)
"""

import copy
import json
import os

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")

# Models that support Groq's strict json_schema structured outputs.
STRICT_SCHEMA_MODELS = {
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
}

_client = None


def get_client():
    """Create the Groq client on first use so imports work without a key."""
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key.startswith("your_"):
            raise ValueError("GROQ_API_KEY not found. Add it to the .env file in the project root.")
        from groq import Groq

        # The SDK retries 429 / 5xx with backoff and honours retry-after.
        _client = Groq(api_key=api_key, max_retries=4, timeout=120)
    return _client


def _is_reasoning_model(model: str) -> bool:
    return model.startswith("openai/gpt-oss")


def _base_kwargs(model: str, temperature: float, max_output_tokens: int) -> dict:
    kwargs = {
        "model": model,
        "temperature": temperature,
        # For reasoning models this budget includes reasoning tokens.
        "max_completion_tokens": max_output_tokens,
    }
    if _is_reasoning_model(model):
        kwargs["reasoning_effort"] = REASONING_EFFORT
    return kwargs


def _messages(prompt: str, system_instruction: str | None = None, history: list | None = None) -> list:
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    for message in history or []:
        role = "assistant" if message["role"] in ("assistant", "model") else message["role"]
        messages.append({"role": role, "content": message["content"]})
    messages.append({"role": "user", "content": prompt})
    return messages


def generate_response(
    prompt: str,
    system_instruction: str = None,
    history: list = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.3,
    top_k: int = None,  # kept for backwards compatibility; Groq does not support top_k
    top_p: float = None,
    max_output_tokens: int = 2048,
) -> str:
    """Plain text completion."""
    kwargs = _base_kwargs(model, temperature, max_output_tokens)
    if top_p is not None:
        kwargs["top_p"] = top_p

    response = get_client().chat.completions.create(
        messages=_messages(prompt, system_instruction, history), **kwargs
    )
    return response.choices[0].message.content or ""


def strict_json_schema(schema: type[BaseModel]) -> dict:
    """Convert a Pydantic model to the subset Groq strict mode accepts.

    Strict mode needs every property required and additionalProperties=false
    on every object. Numeric bounds are dropped here; Pydantic still enforces
    them when the response is validated.
    """
    unsupported = {"title", "default", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}

    def clean(node):
        if isinstance(node, dict):
            node = {k: clean(v) for k, v in node.items() if k not in unsupported}
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            return node
        if isinstance(node, list):
            return [clean(item) for item in node]
        return node

    return clean(copy.deepcopy(schema.model_json_schema()))


def _json_mode_instruction(schema: type[BaseModel]) -> str:
    return (
        "\n\nRespond with a single JSON object only, matching this JSON schema "
        f"exactly (all fields required):\n{json.dumps(strict_json_schema(schema))}"
    )


def generate_structured(
    prompt: str,
    schema: type[BaseModel],
    system_instruction: str | None = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    max_output_tokens: int = 4096,
) -> BaseModel:
    """Return a validated Pydantic object.

    Uses strict json_schema where the model supports it, otherwise JSON mode
    with the schema in the prompt. One repair attempt is made if the output
    fails validation or the strict request is rejected.
    """
    from groq import BadRequestError

    client = get_client()
    kwargs = _base_kwargs(model, temperature, max_output_tokens)
    use_strict = model in STRICT_SCHEMA_MODELS
    system = system_instruction or ""

    def request(strict: bool, extra_user: str = "") -> str:
        if strict:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": strict_json_schema(schema),
                },
            }
            sys_text = system
        else:
            response_format = {"type": "json_object"}
            sys_text = system + _json_mode_instruction(schema)
        response = client.chat.completions.create(
            messages=_messages(prompt + extra_user, sys_text),
            response_format=response_format,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    try:
        content = request(use_strict)
    except BadRequestError:
        if not use_strict:
            raise
        # Strict request rejected (e.g. schema or generation failure): fall back to JSON mode.
        use_strict = False
        content = request(False)

    try:
        return schema.model_validate_json(content)
    except ValidationError as exc:
        content = request(
            use_strict,
            "\n\nYour previous answer was invalid JSON for the schema: "
            f"{str(exc)[:500]}\nReturn a corrected JSON object.",
        )
        return schema.model_validate_json(content)
