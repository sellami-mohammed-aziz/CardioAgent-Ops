import logging
import os
from typing import Optional, Dict, Any, ContextManager
from contextlib import contextmanager
from app.config import settings

logger = logging.getLogger("agent-orchestrator.tracing")

# Optional Langfuse import with fallback
try:
    from langfuse import Langfuse
    HAS_LANGFUSE = True
except ImportError:
    HAS_LANGFUSE = False
    logger.warning("Langfuse package not installed. Running in no-op tracing mode.")


class LangfuseTracer:
    def __init__(self):
        self.enabled = settings.enable_tracing
        self.public_key = os.getenv("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
        self.secret_key = os.getenv("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
        self.host = os.getenv("LANGFUSE_HOST", settings.langfuse_host)
        
        self.client: Optional[Any] = None
        self._init_client()

    def _init_client(self):
        if not self.enabled:
            logger.info("Langfuse tracing disabled by configuration.")
            return

        if HAS_LANGFUSE:
            try:
                # Initialize Langfuse client
                self.client = Langfuse(
                    public_key=self.public_key,
                    secret_key=self.secret_key,
                    host=self.host
                )
                logger.info(f"Langfuse tracer initialized successfully connected to host '{self.host}'.")
            except Exception as exc:
                logger.warning(f"Failed to initialize Langfuse client ({exc}). Operating in fallback mode.")
                self.client = None
        else:
            self.client = None

    def create_trace(self, name: str, user_id: Optional[str] = "cardio-agent-user", metadata: Optional[Dict[str, Any]] = None) -> Any:
        """Creates a new top-level Langfuse trace for an agent workflow run."""
        if self.client is not None:
            try:
                return self.client.trace(
                    name=name,
                    user_id=user_id,
                    metadata=metadata or {}
                )
            except Exception as e:
                logger.warning(f"Error creating Langfuse trace: {e}")
        return DummyTrace(name=name)

    @contextmanager
    def span(self, name: str, trace: Optional[Any] = None, input_data: Optional[Any] = None, metadata: Optional[Dict[str, Any]] = None):
        """Context manager for tracing agent node execution spans."""
        span_obj = None
        if self.client is not None and trace is not None and hasattr(trace, "span"):
            try:
                span_obj = trace.span(
                    name=name,
                    input=input_data,
                    metadata=metadata or {}
                )
            except Exception as e:
                logger.warning(f"Error starting Langfuse span '{name}': {e}")

        try:
            yield span_obj
        finally:
            if span_obj is not None and hasattr(span_obj, "end"):
                try:
                    span_obj.end()
                except Exception as e:
                    logger.warning(f"Error ending Langfuse span '{name}': {e}")

    def flush(self):
        """Flushes pending events to Langfuse server."""
        if self.client is not None and hasattr(self.client, "flush"):
            try:
                self.client.flush()
            except Exception as e:
                logger.warning(f"Error flushing Langfuse traces: {e}")


class DummyTrace:
    """Fallback no-op trace representation when Langfuse is offline or disabled."""
    def __init__(self, name: str):
        self.name = name

    def span(self, name: str, input: Optional[Any] = None, metadata: Optional[Dict[str, Any]] = None):
        return DummySpan(name)

    def generation(self, name: str, input: Optional[Any] = None, output: Optional[Any] = None):
        return DummySpan(name)

    def end(self, *args, **kwargs):
        pass


class DummySpan:
    def __init__(self, name: str):
        self.name = name

    def end(self, *args, **kwargs):
        pass

    def update(self, *args, **kwargs):
        pass


# Global tracer singleton instance
tracer = LangfuseTracer()
