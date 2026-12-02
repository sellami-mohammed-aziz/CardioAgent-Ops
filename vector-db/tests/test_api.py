import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.main import app, get_vector_store


class FakeVectorStore:
    def get_vector_count(self):
        return 2

    def search_similarity(self, query, top_k):
        assert query
        return [
            {
                "id": "esc-1",
                "title": "Guideline",
                "content": "Clinical guidance",
                "score": 0.9,
            }
        ][:top_k]

    def add_documents(self, documents):
        return len(documents)

    def get_all_documents(self):
        return [{"id": "esc-1", "title": "Guideline", "content": "Clinical guidance"}]


@pytest.fixture
def client():
    app.dependency_overrides[get_vector_store] = FakeVectorStore
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_fastapi_startup_does_not_create_vector_store(monkeypatch):
    calls = []

    def create_store():
        calls.append(True)
        return FakeVectorStore()

    get_vector_store.cache_clear()
    monkeypatch.setattr(main_module, "VectorStoreManager", create_store)
    with TestClient(app):
        pass

    assert calls == []
    get_vector_store.cache_clear()


def test_health_endpoint_uses_store_dependency(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["indexed_vectors_count"] == 2


def test_search_endpoint_uses_store_dependency(client):
    response = client.post(
        "/search",
        json={"query": "mitral murmur", "top_k": 3},
    )

    assert response.status_code == 200
    assert response.json()["documents"][0]["id"] == "esc-1"


def test_ingest_endpoint_uses_chunked_indexing_and_preserves_metadata(
    client,
    monkeypatch,
):
    indexed = {}

    def fake_index_documents(documents, vector_store):
        indexed["documents"] = documents
        indexed["vector_store"] = vector_store
        return {
            "source_documents": len(documents),
            "chunks": 1,
        }

    monkeypatch.setattr(main_module, "index_documents", fake_index_documents)
    response = client.post(
        "/ingest",
        json={
            "documents": [
                {
                    "id": "esc-test-01",
                    "title": "Test",
                    "content": "Content",
                    "keywords": [],
                    "section": "Section 1",
                }
            ]
        },
    )

    assert response.status_code == 201
    assert response.json()["total_vectors"] == 2
    assert response.json()["source_documents"] == 1
    assert response.json()["chunks"] == 1
    assert indexed["documents"][0]["section"] == "Section 1"
    assert isinstance(indexed["vector_store"], FakeVectorStore)


def test_documents_endpoint_uses_store_dependency(client):
    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["total"] == 1
