import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "indexed_vectors_count" in data
    assert data["indexed_vectors_count"] > 0

def test_search_endpoint():
    payload = {
        "query": "souffle holosystolique apexien et insuffisance mitrale",
        "top_k": 3
    }
    response = client.post("/search", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "documents" in data
    assert len(data["documents"]) > 0
    doc = data["documents"][0]
    assert "title" in doc
    assert "content" in doc
    assert "score" in doc

def test_ingest_endpoint():
    payload = {
        "documents": [
            {
                "id": "esc-test-ingest-01",
                "title": "Directive de Test Ingestion Directe",
                "content": "Recommandation pour le contrôle annuel du souffle systolique anfonctionnel.",
                "source": "ESC Test Suite",
                "category": "Test",
                "keywords": ["anfonctionnel", "contrôle"]
            }
        ]
    }
    response = client.post("/ingest", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert "Successfully ingested" in data["message"]
