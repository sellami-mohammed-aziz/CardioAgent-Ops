import pytest
from app.clients.llm_client import LLMClient
from app.clients.vector_db_client import VectorDBClient
from app.agents.analyst import AnalystAgent
from app.agents.cardiologist import CardiologistAgent
from app.agents.auditor import AuditorAgent
from app.schemas.models import AudioFeatureContext


@pytest.mark.asyncio
async def test_analyst_agent():
    llm = LLMClient()
    analyst = AnalystAgent(llm)

    state = {
        "question": "Analyse de souffle cardiaque systolique chez un patient de 50 ans",
        "audio_context": AudioFeatureContext(predicted_class="Murmur", probabilities={"Murmur": 0.88})
    }

    result = await analyst.run(state)
    assert "analyst_output" in result
    out = result["analyst_output"]
    assert out.problem_summary is not None
    assert out.rag_search_query is not None


@pytest.mark.asyncio
async def test_cardiologist_agent():
    llm = LLMClient()
    vdb = VectorDBClient()
    cardiologist = CardiologistAgent(llm, vdb)

    state = {
        "question": "Souffle systolique apexien",
        "audio_context": AudioFeatureContext(predicted_class="Murmur", probabilities={"Murmur": 0.88}),
        "analyst_output": None
    }

    result = await cardiologist.run(state)
    assert "retrieved_documents" in result
    assert len(result["retrieved_documents"]) > 0
    assert "cardiologist_output" in result
    out = result["cardiologist_output"]
    assert out.confidence_score >= 0.0


@pytest.mark.asyncio
async def test_auditor_agent():
    llm = LLMClient()
    vdb = VectorDBClient()
    cardiologist = CardiologistAgent(llm, vdb)
    auditor = AuditorAgent(llm)

    state = {
        "question": "Souffle systolique apexien",
        "retrieved_documents": await vdb.search("Souffle"),
        "cardiologist_output": (await cardiologist.run({"question": "Souffle"}))["cardiologist_output"]
    }

    result = await auditor.run(state)
    assert "audit_output" in result
    assert "approved" in result
    assert isinstance(result["approved"], bool)
