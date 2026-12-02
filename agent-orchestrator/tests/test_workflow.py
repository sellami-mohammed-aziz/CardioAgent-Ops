import pytest
from app.clients.llm_client import LLMClient
from app.clients.audio_engine_client import AudioEngineClient
from app.config import settings
from app.agents.audio_agent import AudioAgent
from app.agents.analyst import AnalystAgent
from app.agents.cardiologist import CardiologistAgent
from app.agents.auditor import AuditorAgent
from app.graph.workflow import build_graph
from app.graph.nodes import create_initial_state
from app.schemas.models import AudioFeatureContext


class FixedVectorDB:
    """Return a synthetic score for the normal workflow path."""

    async def search(self, query, top_k=5):
        return [
            {
                "id": "esc-test-01",
                "title": "Test guideline",
                "source": "Test source",
                "content": "Relevant guideline content",
                "score": 0.9,
            }
        ][:top_k]


@pytest.mark.asyncio
async def test_full_graph_execution(audio_engine_result, monkeypatch):
    monkeypatch.setattr(settings, "rag_min_relevance_score", 0.5)
    llm = LLMClient()
    vdb = FixedVectorDB()

    analyst = AnalystAgent(llm)
    cardiologist = CardiologistAgent(llm, vdb)
    auditor = AuditorAgent(llm)
    audio_agent = AudioAgent(AudioEngineClient())

    graph = build_graph(audio_agent, analyst, cardiologist, auditor)

    initial_state = create_initial_state(
        question="Souffle holosystolique détecté lors de l'auscultation.",
        audio_context=AudioFeatureContext.model_validate(audio_engine_result)
    )

    final_state = await graph.ainvoke(initial_state)

    assert final_state["analyst_output"] is not None
    assert final_state["cardiologist_output"] is not None
    assert final_state["audit_output"] is not None
    assert len(final_state["retrieved_documents"]) > 0
    assert "approved" in final_state
