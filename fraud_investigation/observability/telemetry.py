import logging
import os
import socket
from urllib.parse import urlparse

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    OTLPSpanExporter,
)

logger = logging.getLogger(__name__)

DEFAULT_ENDPOINT = "http://localhost:4318/v1/traces"


def _collector_reachable(endpoint: str, timeout: float = 0.5) -> bool:
    """Quick TCP check so we don't spam retries when Jaeger isn't running."""
    parsed = urlparse(endpoint)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((parsed.hostname or "localhost", port), timeout=timeout):
            return True
    except OSError:
        return False


def configure_telemetry():
    # Avoid configuring the provider repeatedly on Streamlit reruns.
    if isinstance(trace.get_tracer_provider(), TracerProvider):
        return

    resource = Resource.create({
        "service.name": "aml-investigation-copilot",
        "deployment.environment": "demo",
    })

    provider = TracerProvider(resource=resource)
    trace.set_tracer_provider(provider)

    # OTEL_TRACES_EXPORTER=none disables export explicitly.
    if os.getenv("OTEL_TRACES_EXPORTER", "").lower() == "none":
        return

    endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", DEFAULT_ENDPOINT)

    if not _collector_reachable(endpoint):
        # Spans are still created (in-app trace and span context work);
        # they just aren't exported. Start Jaeger and restart the app to export.
        # Jaeger is optional, so this is informational rather than a warning.
        logger.info(
            "OpenTelemetry collector not reachable at %s; span export disabled. "
            "Start Jaeger and restart the app to view traces.",
            endpoint,
        )
        return

    exporter = OTLPSpanExporter(endpoint=endpoint, timeout=3)
    provider.add_span_processor(BatchSpanProcessor(exporter))


def get_tracer():
    return trace.get_tracer("aml-investigation-copilot")
