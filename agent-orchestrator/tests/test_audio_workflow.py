from io import BytesIO

import pytest

from app.graph.nodes import create_initial_state
from app.graph.workflow import build_graph
from app.schemas.audio_contract import AudioEngineResult


@pytest.mark.asyncio
async def test_audio_node_precedes_agents_and_runs_once_during_audit_retry(
    audio_engine_result,
):
    events = []
    expected_result = AudioEngineResult.model_validate(audio_engine_result)

    class FakeAudioAgent:
        async def run(self, audio_file, filename, content_type):
            events.append(("audio", filename, audio_file.read(), content_type))
            audio_file.seek(0)
            return expected_result

    class FakeAnalyst:
        async def run(self, state):
            events.append(("analyst", state["audio_context"]))
            return {"analyst_output": "analysis"}

    class FakeCardiologist:
        async def run(self, state):
            events.append(("cardiologist", state["audio_context"]))
            return {"cardiologist_output": "cardiology"}

    class FakeAuditor:
        async def run(self, state):
            attempt = state.get("retry_count", 0)
            events.append(("auditor", attempt))
            approved = attempt == 1
            return {
                "approved": approved,
                "retry_count": attempt if approved else attempt + 1,
                "audit_output": "audit",
            }

    audio_file = BytesIO(b"wav-data")
    graph = build_graph(
        FakeAudioAgent(),
        FakeAnalyst(),
        FakeCardiologist(),
        FakeAuditor(),
    )

    result = await graph.ainvoke(
        create_initial_state(
            question="Analyse le signal cardiaque",
            audio_file=audio_file,
            audio_filename="sample.wav",
            audio_content_type="audio/wav",
        )
    )

    assert [event[0] for event in events] == [
        "audio",
        "analyst",
        "cardiologist",
        "auditor",
        "cardiologist",
        "auditor",
    ]
    assert sum(event[0] == "audio" for event in events) == 1
    assert events[1][1] is expected_result
    assert events[2][1] is expected_result
    assert result["audio_context"] is expected_result
    assert result["audio_file"] is None
    assert result["audio_filename"] is None
    assert result["audio_content_type"] is None


@pytest.mark.asyncio
async def test_audio_node_skips_without_file_and_preserves_existing_context(
    audio_engine_result,
):
    expected_result = AudioEngineResult.model_validate(audio_engine_result)
    events = []

    class UnexpectedAudioAgent:
        async def run(self, **kwargs):
            pytest.fail("AudioAgent must not analyze when no stream is provided")

    class FakeAnalyst:
        async def run(self, state):
            events.append(("analyst", state["audio_context"]))
            return {"analyst_output": "analysis"}

    class FakeCardiologist:
        async def run(self, state):
            events.append(("cardiologist", state["audio_context"]))
            return {"cardiologist_output": "cardiology"}

    class FakeAuditor:
        async def run(self, state):
            events.append(("auditor", None))
            return {"approved": True, "retry_count": 0}

    graph = build_graph(
        UnexpectedAudioAgent(),
        FakeAnalyst(),
        FakeCardiologist(),
        FakeAuditor(),
    )
    result = await graph.ainvoke(
        create_initial_state(
            question="Analyse le signal cardiaque",
            audio_context=expected_result,
        )
    )

    assert [event[0] for event in events] == [
        "analyst",
        "cardiologist",
        "auditor",
    ]
    assert events[0][1] is expected_result
    assert events[1][1] is expected_result
    assert result["audio_context"] is expected_result
    assert result["audio_file"] is None


@pytest.mark.parametrize(
    ("decision_status", "decision_reason"),
    [
        ("no_documents", "no_documents_returned"),
        ("insufficient_relevance", "no_documents_met_relevance_threshold"),
    ],
)
@pytest.mark.asyncio
async def test_rag_abstention_ends_workflow_after_audio_and_analyst(
    audio_engine_result,
    decision_status,
    decision_reason,
):
    events = []
    expected_result = AudioEngineResult.model_validate(audio_engine_result)

    class FakeAudioAgent:
        async def run(self, audio_file, filename, content_type):
            events.append(("audio", filename, audio_file.read(), content_type))
            audio_file.seek(0)
            return expected_result

    class FakeAnalyst:
        async def run(self, state):
            events.append(("analyst", state["audio_context"]))
            return {"analyst_output": "analysis"}

    class FakeCardiologist:
        async def run(self, state):
            events.append(("cardiologist", state["audio_context"]))
            return {
                "rag_abstained": True,
                "rag_decision": {
                    "status": decision_status,
                    "reason": decision_reason,
                    "retrieved_count": 0 if decision_status == "no_documents" else 1,
                    "accepted_count": 0,
                    "raw_scores": [] if decision_status == "no_documents" else [0.4],
                    "accepted_documents": [],
                },
                "retrieved_documents": [],
                "cardiologist_output": "abstention",
                "approved": False,
            }

    class UnexpectedAuditor:
        async def run(self, state):
            pytest.fail("Auditor must not run after a RAG abstention")

    graph = build_graph(
        FakeAudioAgent(),
        FakeAnalyst(),
        FakeCardiologist(),
        UnexpectedAuditor(),
    )

    result = await graph.ainvoke(
        create_initial_state(
            question="Analyse le signal cardiaque",
            audio_file=BytesIO(b"wav-data"),
            audio_filename="sample.wav",
            audio_content_type="audio/wav",
        )
    )

    assert [event[0] for event in events] == ["audio", "analyst", "cardiologist"]
    assert events[0][1:] == ("sample.wav", b"wav-data", "audio/wav")
    assert events[1][1] is expected_result
    assert events[2][1] is expected_result
    assert result["rag_abstained"] is True
    assert result["rag_decision"]["status"] == decision_status
    assert result["rag_decision"]["reason"] == decision_reason
    assert result["approved"] is False
    assert result["retry_count"] == 0
    assert result["audit_output"] is None
    assert result["audio_context"] is expected_result
