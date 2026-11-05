import pytest
from app.embeddings import EmbeddingEngine
from app.vector_store import VectorStoreManager

def test_embedding_engine():
    engine = EmbeddingEngine()
    vector = engine.embed_text("souffle mitral holosystolique")
    assert isinstance(vector, list)
    assert len(vector) > 0

def test_vector_store_initialization_and_search():
    store = VectorStoreManager()
    count = store.get_vector_count()
    assert count > 0

    results = store.search_similarity("auscultation souffle mitral", top_k=3)
    assert len(results) > 0
    first_hit = results[0]
    assert "title" in first_hit
    assert "content" in first_hit
    assert "score" in first_hit
    assert first_hit["score"] >= 0.0

def test_add_and_search_custom_document():
    store = VectorStoreManager()
    custom_doc = [{
        "id": "test-doc-999",
        "title": "Directive Spéciale Sténose Aortique",
        "content": "Le souffle systolique d'éjection en crescendodecrescendo au 2ème espace intercostal droit est caractéristique du rétrécissement aortique.",
        "source": "ESC Test 2026",
        "category": "Test",
        "keywords": ["sténose", "aortique", "éjection"]
    }]
    
    added = store.add_documents(custom_doc)
    assert added == 1

    results = store.search_similarity("rétrécissement aortique souffle éjection", top_k=2)
    assert len(results) > 0
    ids = [d.get("id") for d in results]
    assert "test-doc-999" in ids
