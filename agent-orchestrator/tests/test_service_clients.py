import json
from types import SimpleNamespace

import httpx
import pytest

from app import config as config_module
from app.clients import llm_client as llm_module
from app.clients import vector_db_client as vector_module
from app.clients.vector_db_client import VectorDBClient
from app.schemas.models import (
    AnalystOutput,
    AuditOutput,
    CardiologistOutput,
)
from app.clients.llm_client import StructuredOutputError


def test_local_service_url_defaults(monkeypatch):
    for variable in (
        "LLM_SERVER_URL",
        "VECTOR_DB_URL",
        "EMBEDDING_MODEL_NAME",
        "EMBEDDING_MODEL_REVISION",
        "VECTOR_DIMENSION",
    ):
        monkeypatch.delenv(variable, raising=False)

    settings = config_module.Settings(_env_file=None)

    assert settings.llm_server_url == "http://localhost:11434"
    assert settings.vector_db_url == "http://localhost:6333"
    assert settings.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_model_revision == "main"
    assert settings.vector_dimension == 384


@pytest.mark.asyncio
async def test_llm_client_uses_non_streaming_ollama_api(monkeypatch):
    calls = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "generated"}

    class FakeAsyncClient:
        def __init__(self, timeout):
            calls["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, json):
            calls["url"] = url
            calls["payload"] = json
            return FakeResponse()

    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    monkeypatch.setattr(llm_module.settings, "llm_model", "test-model")
    monkeypatch.setattr(llm_module.httpx, "AsyncClient", FakeAsyncClient)

    result = await llm_module.LLMClient("http://ollama:11434").generate("test prompt")

    assert result == "generated"
    assert calls["url"] == "http://ollama:11434/api/generate"
    assert calls["timeout"] == llm_module.settings.timeout_seconds
    assert calls["payload"] == {
        "model": "test-model",
        "prompt": "test prompt",
        "stream": False,
    }


@pytest.mark.asyncio
async def test_llm_structured_request_uses_pydantic_json_schema(monkeypatch):
    calls = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": (
                    '{"problem_summary":"Summary",'
                    '"key_symptoms_and_features":["murmur"],'
                    '"rag_search_query":"ESC murmur",'
                    '"urgency_level":"MEDIUM"}'
                )
            }

    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, json):
            calls["url"] = url
            calls["payload"] = json
            return FakeResponse()

    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    monkeypatch.setattr(llm_module.httpx, "AsyncClient", FakeAsyncClient)

    result = await llm_module.LLMClient("http://ollama:11434").generate_structured(
        "Analyse the request",
        AnalystOutput,
    )

    assert result.problem_summary == "Summary"
    assert calls["url"] == "http://ollama:11434/api/generate"
    assert calls["payload"]["format"] == AnalystOutput.model_json_schema()
    assert "problem_summary" in calls["payload"]["prompt"]
    assert calls["payload"]["stream"] is False


@pytest.mark.asyncio
async def test_llm_structured_output_accepts_valid_analyst_json(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    client = llm_module.LLMClient()
    responses = iter(
        [
            '{"problem_summary":"Summary",'
            '"key_symptoms_and_features":["murmur"],'
            '"rag_search_query":"ESC murmur",'
            '"urgency_level":"MEDIUM"}'
        ]
    )

    async def generate(prompt, response_format=None):
        assert response_format == AnalystOutput.model_json_schema()
        return next(responses)

    monkeypatch.setattr(client, "generate", generate)

    result = await client.generate_structured("Analyse", AnalystOutput)

    assert result == AnalystOutput(
        problem_summary="Summary",
        key_symptoms_and_features=["murmur"],
        rag_search_query="ESC murmur",
        urgency_level="MEDIUM",
    )


@pytest.mark.asyncio
async def test_llm_structured_output_retries_unexpected_wrapper(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    client = llm_module.LLMClient()
    responses = iter(
        [
            '{"resultatAnalyse":{"problem_summary":"Summary",'
            '"rag_search_query":"ESC murmur"}}',
            '{"problem_summary":"Summary",'
            '"key_symptoms_and_features":["murmur"],'
            '"rag_search_query":"ESC murmur",'
            '"urgency_level":"MEDIUM"}',
        ]
    )
    prompts = []

    async def generate(prompt, response_format=None):
        prompts.append(prompt)
        return next(responses)

    monkeypatch.setattr(client, "generate", generate)

    result = await client.generate_structured("Analyse", AnalystOutput)

    assert result.problem_summary == "Summary"
    assert len(prompts) == 2
    assert "resultatAnalyse" not in prompts[1]
    assert "problem_summary" in prompts[1]


@pytest.mark.asyncio
async def test_llm_structured_output_extracts_json_surrounded_by_text(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    client = llm_module.LLMClient()

    async def generate(prompt, response_format=None):
        return (
            "Voici le résultat demandé : "
            '{"problem_summary":"Summary",'
            '"key_symptoms_and_features":[],"rag_search_query":"ESC murmur"}'
            " Fin de la réponse."
        )

    monkeypatch.setattr(client, "generate", generate)

    result = await client.generate_structured("Analyse", AnalystOutput)

    assert result.problem_summary == "Summary"


@pytest.mark.asyncio
async def test_llm_structured_output_rejects_missing_required_fields(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    client = llm_module.LLMClient()
    calls = []

    async def generate(prompt, response_format=None):
        calls.append(prompt)
        return '{"key_symptoms_and_features":[]}'

    monkeypatch.setattr(client, "generate", generate)

    with pytest.raises(StructuredOutputError, match="after 2 attempts") as error:
        await client.generate_structured("Analyse", AnalystOutput)

    assert len(calls) == llm_module.STRUCTURED_OUTPUT_ATTEMPTS
    assert "problem_summary: missing" in str(error.value)
    assert "rag_search_query: missing" in str(error.value)


@pytest.mark.asyncio
async def test_llm_structured_output_rejects_invalid_json_after_retries(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    client = llm_module.LLMClient()
    calls = []

    async def generate(prompt, response_format=None):
        calls.append(prompt)
        return '{"problem_summary":'

    monkeypatch.setattr(client, "generate", generate)

    with pytest.raises(StructuredOutputError, match="invalid JSON") as error:
        await client.generate_structured("Analyse", AnalystOutput)

    assert len(calls) == llm_module.STRUCTURED_OUTPUT_ATTEMPTS
    assert isinstance(error.value.__cause__, json.JSONDecodeError)


@pytest.mark.asyncio
async def test_llm_mock_selects_auditor_schema_before_cardiologist_keywords(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "mock_mode", True)
    prompt = (
        "Analyse Cardiologue à auditer. "
        "Génère une réponse structurée au format AuditOutput."
    )

    result = await llm_module.LLMClient().generate_structured(prompt, AuditOutput)

    assert result.approved is True
    assert result.rag_grounded is True
    assert result.safety_compliant is True
    assert result.score == 0.95


@pytest.mark.asyncio
async def test_llm_mock_keeps_cardiologist_response_with_auditor_feedback(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "mock_mode", True)
    prompt = (
        "Tu es un Agent Cardiologue. "
        "REMARQUES DE L'AUDITEUR À CORRIGER. "
        "Génère une réponse structurée au format CardiologistOutput."
    )

    result = await llm_module.LLMClient().generate_structured(
        prompt,
        CardiologistOutput,
    )

    assert result.confidence_score == 0.88
    assert result.esc_guideline_references


@pytest.mark.asyncio
async def test_llm_client_rejects_non_object_response(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return ["not", "an", "object"]

    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, json):
            return FakeResponse()

    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    monkeypatch.setattr(llm_module.httpx, "AsyncClient", FakeAsyncClient)

    with pytest.raises(ValueError, match="JSON object"):
        await llm_module.LLMClient("http://ollama:11434").generate("test prompt")


@pytest.mark.asyncio
async def test_llm_client_propagates_http_errors(monkeypatch):
    class FakeResponse:
        status_code = 503

        def raise_for_status(self):
            request = httpx.Request("POST", "http://ollama:11434/api/generate")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("unavailable", request=request, response=response)

    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, json):
            return FakeResponse()

    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    monkeypatch.setattr(llm_module.httpx, "AsyncClient", FakeAsyncClient)

    with pytest.raises(httpx.HTTPStatusError):
        await llm_module.LLMClient("http://ollama:11434").generate("test prompt")


@pytest.mark.asyncio
async def test_vector_client_uses_qdrant_collection(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    monkeypatch.setattr(llm_module.settings, "vector_dimension", 2)
    calls = {}

    class FakeVector(list):
        def tolist(self):
            return list(self)

    class FakeEmbeddingModel:
        def __init__(self, model_name, revision, local_files_only, device):
            calls["model"] = {
                "model_name": model_name,
                "revision": revision,
                "local_files_only": local_files_only,
                "device": device,
            }

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, query, normalize_embeddings):
            assert query == "test query"
            assert normalize_embeddings is True
            return FakeVector([0.1, 0.2])

    class FakeQdrantClient:
        def __init__(self, url, timeout):
            calls["url"] = url
            calls["timeout"] = timeout

        def collection_exists(self, collection_name):
            calls["collection_name"] = collection_name
            return True

        def get_collection(self, collection_name):
            return SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(
                        vectors=vector_module.models.VectorParams(
                            size=2,
                            distance=vector_module.models.Distance.COSINE,
                        )
                    )
                )
            )

        def query_points(self, **kwargs):
            calls["query"] = kwargs
            return SimpleNamespace(
                points=[
                    SimpleNamespace(
                        id="point-1",
                        payload={"title": "Guideline", "record_type": "chunk"},
                        score=0.9,
                    )
                ]
            )

    monkeypatch.setattr(vector_module, "QdrantClient", FakeQdrantClient)
    monkeypatch.setattr(vector_module, "SentenceTransformer", FakeEmbeddingModel)
    client = VectorDBClient("http://vector-db:6333")
    monkeypatch.setattr(llm_module.settings, "collection_name", "test-guidelines")

    results = await client.search("test query", top_k=2)

    assert calls["url"] == "http://vector-db:6333"
    assert calls["timeout"] == llm_module.settings.timeout_seconds
    assert calls["model"] == {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "main",
        "local_files_only": True,
        "device": "cpu",
    }
    assert calls["query"]["query"] == [0.1, 0.2]
    assert calls["query"]["collection_name"] == "test-guidelines"
    query_filter = calls["query"]["query_filter"]
    assert query_filter.must[0].key == "record_type"
    assert query_filter.must[0].match.value == "chunk"
    assert results == [
        {
            "title": "Guideline",
            "record_type": "chunk",
            "id": "point-1",
            "score": 0.9,
        }
    ]


@pytest.mark.asyncio
async def test_qdrant_connection_errors_are_reported(monkeypatch):
    class FakeEmbeddingModel:
        def get_sentence_embedding_dimension(self):
            return llm_module.settings.vector_dimension

        def encode(self, query, normalize_embeddings):
            return [0.1] * llm_module.settings.vector_dimension

    class BrokenQdrantClient:
        def __init__(self, url, timeout):
            pass

        def collection_exists(self, collection_name):
            raise ConnectionError("Qdrant unavailable")

    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    monkeypatch.setattr(vector_module, "QdrantClient", BrokenQdrantClient)
    client = VectorDBClient("http://vector-db:6333")
    client.embedding_model = FakeEmbeddingModel()

    with pytest.raises(RuntimeError, match="Qdrant search failed"):
        await client.search("test query")


@pytest.mark.asyncio
async def test_vector_client_does_not_create_missing_collection(monkeypatch):
    class FakeVector(list):
        def tolist(self):
            return list(self)

    class FakeEmbeddingModel:
        def get_sentence_embedding_dimension(self):
            return llm_module.settings.vector_dimension

        def encode(self, query, normalize_embeddings):
            return FakeVector([0.1] * llm_module.settings.vector_dimension)

    class MissingCollectionClient:
        def __init__(self, url, timeout):
            self.created = False

        def collection_exists(self, collection_name):
            return False

        def create_collection(self, **kwargs):
            self.created = True

    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    monkeypatch.setattr(vector_module, "QdrantClient", MissingCollectionClient)
    client = VectorDBClient("http://vector-db:6333")
    client.embedding_model = FakeEmbeddingModel()

    with pytest.raises(RuntimeError, match="Qdrant search failed"):
        await client.search("query")

    assert client.client.created is False


@pytest.mark.asyncio
async def test_vector_client_rejects_incompatible_collection(monkeypatch):
    class IncompatibleCollectionClient:
        def __init__(self, url, timeout):
            pass

        def collection_exists(self, collection_name):
            return True

        def get_collection(self, collection_name):
            return SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(
                        vectors=vector_module.models.VectorParams(
                            size=383,
                            distance=vector_module.models.Distance.COSINE,
                        )
                    )
                )
            )

    monkeypatch.setattr(llm_module.settings, "mock_mode", False)
    monkeypatch.setattr(llm_module.settings, "vector_dimension", 384)
    monkeypatch.setattr(
        vector_module,
        "QdrantClient",
        IncompatibleCollectionClient,
    )
    client = VectorDBClient("http://vector-db:6333")

    with pytest.raises(RuntimeError, match="Qdrant search failed") as error:
        await client.search("query")

    assert "dimension 383" in str(error.value.__cause__)
