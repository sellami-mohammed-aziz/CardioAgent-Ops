from types import SimpleNamespace

import pytest

import app.initialize_qdrant as cli_module
from app.embeddings import EmbeddingEngine
from app.chunk_adapter import adapt_chunk
from app.chunking import (
    BatchChunkingResult,
    ChunkingError,
    DocumentChunkingResult,
    MedicalDocumentChunker,
    compose_embedding_text,
)
from app.initialize_qdrant import (
    index_documents as index_chunked_documents,
    initialize_qdrant,
    load_documents,
)
from app.vector_store import (
    DOCUMENT_FINGERPRINT_FIELD,
    EMBEDDING_FINGERPRINT_FIELD,
    VectorStoreManager,
)
from qdrant_client.http import models


class FakeEmbeddingEngine:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model_revision = "main"
    dimension = 384

    def __init__(self):
        self.ensure_calls = 0
        self.embed_calls = []

    def ensure_model(self):
        self.ensure_calls += 1

    def embed_text(self, text):
        self.embed_calls.append(text)
        return [0.25] * self.dimension


class FakeQdrantClient:
    def __init__(self, vector_config=None):
        self.vector_config = vector_config
        self.points = {}
        self.upsert_calls = []
        self.payload_updates = []
        self.collection_created = False
        self.search_calls = []

    def get_collections(self):
        names = ["esc_guidelines"] if self.vector_config is not None else []
        return SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in names]
        )

    def create_collection(self, collection_name, vectors_config):
        assert collection_name == "esc_guidelines"
        self.vector_config = vectors_config
        self.collection_created = True
        return True

    def get_collection(self, collection_name):
        assert collection_name == "esc_guidelines"
        if self.vector_config is None:
            raise RuntimeError("collection does not exist")
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(vectors=self.vector_config)
            ),
            points_count=len(self.points),
        )

    def retrieve(self, collection_name, ids, with_payload, with_vectors):
        assert collection_name == "esc_guidelines"
        assert with_payload is True
        assert with_vectors is False
        return [self.points[point_id] for point_id in ids if point_id in self.points]

    def upsert(self, collection_name, points, wait):
        assert collection_name == "esc_guidelines"
        assert wait is True
        self.upsert_calls.append(points)
        for point in points:
            self.points[str(point.id)] = SimpleNamespace(
                id=str(point.id),
                payload=dict(point.payload),
                vector=point.vector,
            )
        return True

    def set_payload(self, collection_name, points, payload, wait):
        assert collection_name == "esc_guidelines"
        assert wait is True
        self.payload_updates.append((points, payload))
        for point_id in points:
            self.points[str(point_id)].payload.update(payload)

    def scroll(
        self,
        collection_name,
        scroll_filter,
        limit,
        offset,
        with_payload,
        with_vectors,
    ):
        assert collection_name == "esc_guidelines"
        assert with_payload is True
        assert with_vectors is False
        source_id = next(
            condition.match.value
            for condition in scroll_filter.must
            if condition.key == "document_id"
        )
        matching = [
            point
            for point in self.points.values()
            if point.payload.get("record_type") == "chunk"
            and point.payload.get("document_id") == source_id
        ]
        return matching[:limit], None

    def query_points(self, **kwargs):
        self.search_calls.append(kwargs)
        return SimpleNamespace(
            points=[
                SimpleNamespace(
                    id="chunk-point",
                    payload={"record_type": "chunk", "content": "Text"},
                    score=0.9,
                )
            ]
        )


def make_store(client=None, engine=None):
    qdrant = client or FakeQdrantClient()
    embeddings = engine or FakeEmbeddingEngine()
    return VectorStoreManager(client=qdrant, embedding_engine=embeddings), qdrant, embeddings


class TestTokenizer:
    name_or_path = "test-tokenizer"
    init_kwargs = {}
    encoder_max_tokens = 256

    def encode(self, text, add_special_tokens=True, truncation=False):
        assert truncation is False
        tokens = text.split()
        return ["<s>", *tokens, "</s>"] if add_special_tokens else tokens


def make_test_chunker():
    return MedicalDocumentChunker(tokenizer=TestTokenizer())


def test_load_documents_reads_and_validates_json(tmp_path):
    path = tmp_path / "esc.json"
    path.write_text(
        '[{"id":"esc-1","title":"Title","content":"Content","keywords":["term"]}]',
        encoding="utf-8",
    )

    documents = load_documents(str(path))

    assert documents[0]["id"] == "esc-1"


def test_load_documents_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "esc.json"
    path.write_text(
        '[{"id":"esc-1","title":"One","content":"Text"},'
        '{"id":"esc-1","title":"Two","content":"Text"}]',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate ESC document id"):
        load_documents(str(path))


def test_prepare_text_uses_title_content_and_keywords():
    assert VectorStoreManager.prepare_text(
        {"title": "Title", "content": "Content", "keywords": ["one", "two"]}
    ) == "Title Content one two"


def test_chunk_adapter_preserves_metadata_and_exact_embedding_text():
    chunk = {
        "chunk_id": "chunk-1",
        "document_id": "doc-1",
        "document_title": "Guide",
        "content": "Écho  multiple.\n\nSecond paragraph.",
        "keywords": ["heart", "test"],
        "section": "Section 1",
        "page_start": None,
    }

    adapted = adapt_chunk(chunk)

    assert adapted is not chunk
    assert adapted["id"] == "chunk-1"
    assert adapted["title"] == "Guide"
    assert adapted["content"] == chunk["content"]
    assert adapted["keywords"] == chunk["keywords"]
    assert adapted["document_id"] == "doc-1"
    assert adapted["section"] == "Section 1"
    assert adapted["record_type"] == "chunk"
    assert (
        compose_embedding_text(chunk)
        == VectorStoreManager.prepare_text(adapted)
    )


def test_chunk_adapter_handles_null_title_and_missing_keywords():
    chunk = {
        "chunk_id": "chunk-1",
        "document_id": "doc-1",
        "document_title": None,
        "content": "Texte avec accents.",
    }

    adapted = adapt_chunk(chunk)

    assert adapted["title"] == ""
    assert "keywords" not in adapted
    assert compose_embedding_text(chunk) == "Texte avec accents."
    assert VectorStoreManager.prepare_text(adapted) == "Texte avec accents."


@pytest.mark.parametrize(
    "overrides",
    [
        {"content": ""},
        {"content": " \n\t "},
        {"content": None},
        {"content": 42},
        {"chunk_id": ""},
        {"keywords": "not-a-list"},
        {"keywords": [1]},
    ],
)
def test_chunk_adapter_rejects_empty_or_invalid_values(overrides):
    chunk = {
        "chunk_id": "chunk-1",
        "document_id": "doc-1",
        "document_title": "Guide",
        "content": "Valid text.",
        "keywords": [],
        **overrides,
    }

    with pytest.raises(ChunkingError):
        adapt_chunk(chunk)


def test_point_ids_are_deterministic_uuid5():
    first = VectorStoreManager.point_id_for_document("esc-2021-vhd-01")
    second = VectorStoreManager.point_id_for_document("esc-2021-vhd-01")

    assert first == second


def test_missing_collection_is_created_with_expected_configuration():
    store, client, _ = make_store()

    store.ensure_collection()

    assert client.collection_created is True
    assert client.vector_config.size == 384
    assert client.vector_config.distance == models.Distance.COSINE


@pytest.mark.parametrize(
    "vector_config, message",
    [
        (models.VectorParams(size=768, distance=models.Distance.COSINE), "dimension"),
        (models.VectorParams(size=384, distance=models.Distance.DOT), "distance"),
    ],
)
def test_incompatible_collection_is_rejected(vector_config, message):
    store, _, _ = make_store(
        client=FakeQdrantClient(vector_config=vector_config)
    )

    with pytest.raises(ValueError, match=message):
        store.ensure_collection()


def test_initialization_inserts_documents_and_skips_unchanged_content():
    store, client, engine = make_store()
    documents = [
        {
            "id": "esc-1",
            "title": "Title",
            "content": "Content",
            "keywords": ["term"],
        }
    ]

    first = store.index_documents(documents)
    second = store.index_documents(documents)

    assert first == {"indexed": 1, "updated": 0, "skipped": 0, "total": 1}
    assert second == {"indexed": 0, "updated": 0, "skipped": 1, "total": 1}
    assert len(client.points) == 1
    assert len(client.upsert_calls) == 1
    assert len(engine.embed_calls) == 1


def test_chunk_indexing_uses_exact_composed_text_and_deterministic_ids():
    store, client, engine = make_store()
    chunker = make_test_chunker()
    document = {
        "id": "esc-1",
        "title": "Guide",
        "content": "Écho  multiple.\n\nSecond paragraph.",
        "keywords": ["heart"],
    }
    expected_chunk = chunker.chunk_document(document)[0]
    expected_text = compose_embedding_text(expected_chunk)

    first = index_chunked_documents(
        [document],
        vector_store=store,
        chunker=chunker,
    )
    second = index_chunked_documents(
        [document],
        vector_store=store,
        chunker=chunker,
    )

    point = next(iter(client.points.values()))
    assert first["source_documents"] == 1
    assert first["chunks"] == 1
    assert first["total"] == 1
    assert second["indexed"] == 0
    assert second["skipped"] == 1
    assert len(client.points) == 1
    assert point.payload["id"] == expected_chunk["chunk_id"]
    assert point.payload["document_id"] == "esc-1"
    assert point.payload["chunk_id"] == expected_chunk["chunk_id"]
    assert point.payload["chunk_index"] == 0
    assert point.payload["record_type"] == "chunk"
    assert engine.embed_calls == [expected_text]


def test_reindexing_retires_old_chunks_without_deleting_points():
    store, client, _ = make_store()
    chunker = make_test_chunker()
    original = {
        "id": "esc-1",
        "title": "Guide",
        "content": "Original content.",
        "keywords": [],
    }
    updated = {**original, "content": "Updated content."}

    index_chunked_documents([original], vector_store=store, chunker=chunker)
    index_chunked_documents([updated], vector_store=store, chunker=chunker)

    assert len(client.points) == 2
    active = [
        point
        for point in client.points.values()
        if point.payload["record_type"] == "chunk"
    ]
    stale = [
        point
        for point in client.points.values()
        if point.payload["record_type"] == "stale_chunk"
    ]
    assert len(active) == 1
    assert len(stale) == 1
    assert stale[0].payload["content"] == "Original content."


def test_chunk_indexing_refuses_a_batch_with_manual_review():
    class ReviewChunker:
        def chunk_documents(self, documents):
            return BatchChunkingResult.from_documents(
                [
                    DocumentChunkingResult(
                        document_index=0,
                        document_id="esc-1",
                        status="review_required",
                        review_items=({"reason": "ambiguous"},),
                    )
                ]
            )

    store, client, engine = make_store()

    with pytest.raises(ChunkingError, match="incomplete or invalid"):
        index_chunked_documents(
            [{"id": "esc-1", "title": "Guide", "content": "Text"}],
            vector_store=store,
            chunker=ReviewChunker(),
        )

    assert client.points == {}
    assert engine.ensure_calls == 0


def test_partial_index_is_repaired_without_duplicating_existing_points():
    store, client, engine = make_store()
    first_document = {
        "id": "esc-1",
        "title": "Title one",
        "content": "Content one",
        "keywords": [],
    }
    second_document = {
        "id": "esc-2",
        "title": "Title two",
        "content": "Content two",
        "keywords": [],
    }

    store.index_documents([first_document])
    result = store.index_documents([first_document, second_document])

    assert result == {"indexed": 1, "updated": 0, "skipped": 1, "total": 2}
    assert len(client.points) == 2
    assert len(engine.embed_calls) == 2


def test_changed_model_revision_recomputes_embeddings_without_new_points():
    store, client, engine = make_store()
    document = {"id": "esc-1", "title": "Title", "content": "Content"}

    store.index_documents([document])
    engine.model_revision = "immutable-commit"
    result = store.index_documents([document])

    assert result == {"indexed": 1, "updated": 0, "skipped": 0, "total": 1}
    assert len(client.points) == 1
    assert len(engine.embed_calls) == 2


def test_modified_content_replaces_same_uuid5_point():
    store, client, engine = make_store()
    document = {
        "id": "esc-1",
        "title": "Title",
        "content": "Original",
        "keywords": [],
    }
    point_id = store.point_id_for_document("esc-1")

    store.index_documents([document])
    changed = {**document, "content": "Updated"}
    result = store.index_documents([changed])

    assert result == {"indexed": 1, "updated": 0, "skipped": 0, "total": 1}
    assert len(client.points) == 1
    assert client.points[point_id].payload["content"] == "Updated"
    assert len(engine.embed_calls) == 2


def test_metadata_change_updates_payload_without_reembedding():
    store, client, engine = make_store()
    document = {
        "id": "esc-1",
        "title": "Title",
        "content": "Content",
        "source": "Old source",
        "keywords": [],
    }

    store.index_documents([document])
    result = store.index_documents([{**document, "source": "New source"}])

    assert result == {"indexed": 0, "updated": 1, "skipped": 0, "total": 1}
    assert (
        client.points[store.point_id_for_document("esc-1")].payload["source"]
        == "New source"
    )
    assert len(engine.embed_calls) == 1


def test_index_payload_contains_content_and_model_fingerprints():
    store, client, _ = make_store()

    store.index_documents(
        [{"id": "esc-1", "title": "Title", "content": "Content"}]
    )

    payload = next(iter(client.points.values())).payload
    assert payload[EMBEDDING_FINGERPRINT_FIELD]
    assert payload[DOCUMENT_FINGERPRINT_FIELD]


def test_initialize_qdrant_uses_supplied_store_and_configured_data_file(tmp_path):
    path = tmp_path / "esc.json"
    path.write_text(
        '[{"id":"esc-1","title":"Title","content":"Content","keywords":[]}]',
        encoding="utf-8",
    )
    store, client, _ = make_store()

    result = initialize_qdrant(
        str(path),
        vector_store=store,
        chunker=make_test_chunker(),
    )

    assert result["total"] == 1
    assert len(client.points) == 1
    payload = next(iter(client.points.values())).payload
    assert payload["record_type"] == "chunk"
    assert payload["document_id"] == "esc-1"


def test_similarity_search_filters_to_chunk_payloads():
    store, client, _ = make_store()

    results = store.search_similarity("test query", top_k=2)

    query_filter = client.search_calls[0]["query_filter"]
    assert query_filter.must[0].key == "record_type"
    assert query_filter.must[0].match.value == "chunk"
    assert results == [
        {
            "record_type": "chunk",
            "content": "Text",
            "score": 0.9,
        }
    ]


def test_initialization_fails_when_qdrant_is_unavailable():
    class UnavailableQdrantClient(FakeQdrantClient):
        def get_collections(self):
            raise ConnectionError("Qdrant unavailable")

    store, _, engine = make_store(client=UnavailableQdrantClient())

    with pytest.raises(ConnectionError, match="Qdrant unavailable"):
        store.index_documents(
            [{"id": "esc-1", "title": "Title", "content": "Content"}]
        )

    assert engine.ensure_calls == 0


def test_cli_returns_nonzero_when_initialization_fails(monkeypatch):
    def fail_initialization():
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr(cli_module, "initialize_qdrant", fail_initialization)

    assert cli_module.main() == 1


def test_cli_returns_zero_when_initialization_succeeds(monkeypatch):
    monkeypatch.setattr(
        cli_module,
        "initialize_qdrant",
        lambda: {"indexed": 1, "updated": 0, "skipped": 0, "total": 1},
    )

    assert cli_module.main() == 0


def test_embedding_engine_loads_configured_revision_from_local_cache(monkeypatch):
    import sys
    from types import ModuleType

    calls = {}

    class LocalModel:
        def __init__(self, model_name, revision, local_files_only, device):
            calls["model_name"] = model_name
            calls["revision"] = revision
            calls["local_files_only"] = local_files_only
            calls["device"] = device

        def get_sentence_embedding_dimension(self):
            return 384

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = LocalModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    EmbeddingEngine().ensure_model()

    assert calls == {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "main",
        "local_files_only": True,
        "device": "cpu",
    }


def test_embedding_engine_requires_local_model_and_never_uses_hash_fallback(
    monkeypatch,
):
    import sys
    from types import ModuleType

    def unavailable_model(*_args, **kwargs):
        assert kwargs["local_files_only"] is True
        raise OSError("model missing")

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = unavailable_model
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    engine = EmbeddingEngine()

    with pytest.raises(RuntimeError, match="unavailable locally"):
        engine.ensure_model()
    assert not hasattr(engine, "_fallback_embed")


def test_embedding_engine_rejects_wrong_model_dimension(monkeypatch):
    import sys
    from types import ModuleType

    class WrongDimensionModel:
        def __init__(self, *_args, **_kwargs):
            pass

        def get_sentence_embedding_dimension(self):
            return 128

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = WrongDimensionModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    with pytest.raises(ValueError, match="expected 384"):
        EmbeddingEngine().ensure_model()
