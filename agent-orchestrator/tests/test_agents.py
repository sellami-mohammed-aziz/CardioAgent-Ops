import pytest
from app.clients.llm_client import LLMClient
from app.config import settings
from app.agents.analyst import AnalystAgent
from app.agents.cardiologist import CardiologistAgent
from app.agents.auditor import AuditorAgent
from app.schemas.models import AudioFeatureContext, CardiologistOutput


class FixedVectorDB:
    """Return one document with a synthetic score for normal-path tests."""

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
async def test_analyst_agent(audio_engine_result):
    llm = LLMClient()
    analyst = AnalystAgent(llm)

    state = {
        "question": "Analyse de souffle cardiaque systolique chez un patient de 50 ans",
        "audio_context": AudioFeatureContext.model_validate(audio_engine_result)
    }

    result = await analyst.run(state)
    assert "analyst_output" in result
    out = result["analyst_output"]
    assert out.problem_summary is not None
    assert out.rag_search_query is not None


@pytest.mark.asyncio
async def test_cardiologist_agent(audio_engine_result, monkeypatch):
    monkeypatch.setattr(settings, "rag_min_relevance_score", 0.5)
    llm = LLMClient()
    vdb = FixedVectorDB()
    cardiologist = CardiologistAgent(llm, vdb)

    state = {
        "question": "Souffle systolique apexien",
        "audio_context": AudioFeatureContext.model_validate(audio_engine_result),
        "analyst_output": None
    }

    result = await cardiologist.run(state)
    assert "retrieved_documents" in result
    assert len(result["retrieved_documents"]) > 0
    assert "cardiologist_output" in result
    out = result["cardiologist_output"]
    assert out.confidence_score >= 0.0
    assert out.abstained is False
    assert result["rag_abstained"] is False
    assert result["rag_decision"]["status"] == "available"
    assert result["rag_decision"]["retrieved_count"] == 1
    assert result["rag_decision"]["accepted_count"] == 1


@pytest.mark.asyncio
async def test_cardiologist_sends_only_accepted_documents_to_llm(monkeypatch):
    monkeypatch.setattr(settings, "rag_min_relevance_score", 0.7)
    documents = [
        {
            "id": "synthetic-accepted",
            "source": "Accepted synthetic source",
            "content": "Accepted synthetic content",
            "score": 0.82,
        },
        {
            "id": "synthetic-rejected",
            "source": "Rejected synthetic source",
            "content": "Rejected synthetic content",
            "score": 0.43,
        },
    ]

    class MixedVectorDB:
        async def search(self, query, top_k):
            return documents

    class CapturingLLM:
        prompts = []

        async def generate_structured(self, prompt, target_schema):
            self.prompts.append(prompt)
            return CardiologistOutput(
                auscultation_summary="Synthetic test response",
                confidence_score=0.6,
            )

    llm = CapturingLLM()
    cardiologist = CardiologistAgent(llm, MixedVectorDB())
    result = await cardiologist.run({"question": "Synthetic test query"})

    assert [doc["id"] for doc in result["retrieved_documents"]] == [
        "synthetic-accepted"
    ]
    assert result["rag_decision"]["raw_scores"] == [0.82, 0.43]
    assert "Accepted synthetic source" in llm.prompts[0]
    assert "Accepted synthetic content" in llm.prompts[0]
    assert "Rejected synthetic source" not in llm.prompts[0]
    assert "Rejected synthetic content" not in llm.prompts[0]


@pytest.mark.asyncio
async def test_cardiologist_abstains_without_references(monkeypatch):
    monkeypatch.setattr(settings, "rag_min_relevance_score", None)

    class EmptyVectorDB:
        async def search(self, query, top_k):
            assert query == "Question without references"
            assert top_k == 3
            return []

    class UnexpectedLLM:
        async def generate_structured(self, prompt, target_schema):
            pytest.fail("Cardiologist LLM must not run without references")

    cardiologist = CardiologistAgent(UnexpectedLLM(), EmptyVectorDB())
    state = {"question": "Question without references"}

    result = await cardiologist.run(state)

    output = result["cardiologist_output"]
    assert result["retrieved_documents"] == []
    assert result["rag_abstained"] is True
    assert result["rag_decision"]["status"] == "no_documents"
    assert result["rag_decision"]["reason"] == "no_documents_returned"
    assert output.abstained is True
    assert "aucune référence documentaire" in output.auscultation_summary
    assert output.esc_guideline_references == []
    assert output.differential_diagnosis == []
    assert output.recommended_next_steps == []
    assert output.confidence_score is None
    assert output.disclaimer
    assert result["approved"] is False
    assert result["audit_output"] is None


@pytest.mark.asyncio
async def test_cardiologist_abstains_when_no_threshold_is_configured(monkeypatch):
    monkeypatch.setattr(settings, "rag_min_relevance_score", None)

    class HighSyntheticScoreVectorDB:
        async def search(self, query, top_k):
            return [{"id": "synthetic-1", "content": "Fixture", "score": 0.99}]

    class UnexpectedLLM:
        async def generate_structured(self, prompt, target_schema):
            pytest.fail("No-threshold results must fail closed without an LLM call")

    cardiologist = CardiologistAgent(
        UnexpectedLLM(),
        HighSyntheticScoreVectorDB(),
    )
    result = await cardiologist.run({"question": "Question"})

    assert result["rag_abstained"] is True
    assert result["rag_decision"]["status"] == "insufficient_relevance"
    assert result["rag_decision"]["reason"] == "relevance_threshold_not_configured"
    assert result["rag_decision"]["raw_scores"] == [0.99]
    assert result["retrieved_documents"] == []
    assert result["cardiologist_output"].confidence_score is None


@pytest.mark.asyncio
async def test_cardiologist_abstains_when_all_documents_fail_threshold(monkeypatch):
    monkeypatch.setattr(settings, "rag_min_relevance_score", 0.7)

    class LowSyntheticScoreVectorDB:
        async def search(self, query, top_k):
            return [{"id": "synthetic-1", "content": "Fixture", "score": 0.4}]

    class UnexpectedLLM:
        async def generate_structured(self, prompt, target_schema):
            pytest.fail("Rejected documents must not reach the clinical LLM")

    cardiologist = CardiologistAgent(
        UnexpectedLLM(),
        LowSyntheticScoreVectorDB(),
    )
    result = await cardiologist.run({"question": "Question"})

    assert result["rag_abstained"] is True
    assert result["rag_decision"]["status"] == "insufficient_relevance"
    assert result["rag_decision"]["reason"] == "no_documents_met_relevance_threshold"
    assert result["rag_decision"]["raw_scores"] == [0.4]
    assert result["retrieved_documents"] == []
    assert result["cardiologist_output"].esc_guideline_references == []
    assert result["cardiologist_output"].confidence_score is None


@pytest.mark.asyncio
async def test_cardiologist_does_not_convert_search_errors_to_abstention():
    class BrokenVectorDB:
        async def search(self, query, top_k):
            raise RuntimeError("Qdrant search failed")

    class UnexpectedLLM:
        async def generate_structured(self, prompt, target_schema):
            pytest.fail("Cardiologist LLM must not run after a search error")

    cardiologist = CardiologistAgent(UnexpectedLLM(), BrokenVectorDB())
    state = {"question": "Question"}

    with pytest.raises(RuntimeError, match="Qdrant search failed"):
        await cardiologist.run(state)

    assert state["rag_abstained"] is False


@pytest.mark.asyncio
async def test_auditor_agent(monkeypatch):
    monkeypatch.setattr(settings, "rag_min_relevance_score", 0.5)
    llm = LLMClient()
    vdb = FixedVectorDB()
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
