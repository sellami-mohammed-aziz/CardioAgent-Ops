import os
from urllib.parse import urlparse

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app, get_vector_store

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("QDRANT_TEST_URL"),
        reason="Set QDRANT_TEST_URL to run live Qdrant integration tests",
    ),
]


@pytest.fixture(scope="module", autouse=True)
def configure_qdrant_test_url():
    parsed_url = urlparse(os.environ["QDRANT_TEST_URL"])
    if not parsed_url.hostname:
        pytest.fail("QDRANT_TEST_URL must include a hostname")

    settings.qdrant_host = parsed_url.hostname
    settings.qdrant_port = parsed_url.port or 6333
    get_vector_store.cache_clear()
    yield
    get_vector_store.cache_clear()


def test_vector_search_uses_initialized_qdrant_collection():
    with TestClient(app) as test_client:
        response = test_client.post(
            "/search",
            json={
                "query": "insuffisance mitrale souffle apexien",
                "top_k": 3,
            },
        )

    assert response.status_code == 200
    documents = response.json()["documents"]
    assert documents
    assert any(
        "mitrale" in document.get("content", "").lower()
        or "souffle" in document.get("content", "").lower()
        for document in documents
    )
