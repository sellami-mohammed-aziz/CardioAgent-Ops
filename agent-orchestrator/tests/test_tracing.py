import pytest
from app.tracing import LangfuseTracer, DummyTrace, DummySpan

def test_tracer_initialization():
    tracer = LangfuseTracer()
    assert tracer is not None
    assert isinstance(tracer.enabled, bool)

def test_create_trace_and_spans():
    tracer = LangfuseTracer()
    trace = tracer.create_trace(name="Test Trace", user_id="unit-test-user")
    assert trace is not None

    with tracer.span(name="TestSpan", trace=trace, input_data={"query": "test"}) as s:
        pass  # Span executed successfully

def test_dummy_fallback():
    dummy_trace = DummyTrace(name="MockTrace")
    span = dummy_trace.span("MockSpan")
    assert isinstance(span, DummySpan)
    span.end()
    dummy_trace.end()
