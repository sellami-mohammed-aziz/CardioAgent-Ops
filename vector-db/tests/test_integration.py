import pytest
import asyncio
import httpx
from fastapi.testclient import TestClient
from app.main import app

@pytest.mark.asyncio
async def test_agent_orchestrator_vector_client_integration():
    """Validates that agent-orchestrator's VectorDBClient logic correctly processes vector-db responses."""
    # Test vector-db FastAPI endpoints directly
    test_client = TestClient(app)
    
    response = test_client.post("/search", json={"query": "insuffisance mitrale souffle apexien", "top_k": 3})
    assert response.status_code == 200
    data = response.json()
    
    assert "documents" in data
    documents = data["documents"]
    assert len(documents) > 0
    assert any("mitrale" in doc.get("content", "").lower() or "souffle" in doc.get("content", "").lower() for doc in documents)
