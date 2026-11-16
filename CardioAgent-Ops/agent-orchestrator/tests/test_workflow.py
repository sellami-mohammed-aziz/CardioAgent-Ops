import pytest
from app.clients.llm_client import LLMClient
from app.clients.vector_db_client import VectorDBClient
from app.agents.analyst import AnalystAgent
from app.agents.cardiologist import CardiologistAgent
from app.agents.auditor import AuditorAgent
from app.graph.workflow import build_graph
from app.graph.nodes import create_initial_state
from app.schemas.models import AudioFeatureContext


@pytest.mark.asyncio
async def test_full_graph_execution():
    llm = LLMClient()
    vdb = VectorDBClient()

    analyst = AnalystAgent(llm)
    cardiologist = CardiologistAgent(llm, vdb)
    auditor = AuditorAgent(llm)

    graph = build_graph(analyst, cardiologist, auditor)

    initial_state = create_initial_state(
        question="Souffle holosystolique détecté lors de l'auscultation.",
        audio_context=AudioFeatureContext(
            predicted_class="Murmur",
            probabilities={"Normal": 0.1, "Murmur": 0.9}
        )
    )

    final_state = await graph.ainvoke(initial_state)

    assert final_state["analyst_output"] is not None
    assert final_state["cardiologist_output"] is not None
    assert final_state["audit_output"] is not None
    assert len(final_state["retrieved_documents"]) > 0
    assert "approved" in final_state
