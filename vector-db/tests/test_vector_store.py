from types import SimpleNamespace

import pytest

import app.initialize_qdrant as cli_module
from app.embeddings import EmbeddingEngine
from app.initialize_qdrant import initialize_qdrant, load_documents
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


def make_store(client=None, engine=None):
    qdrant = client or FakeQdrantClient()
    embeddings = engine or FakeEmbeddingEngine()
    return VectorStoreManager(client=qdrant, embedding_engine=embeddings), qdrant, embeddings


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

    result = initialize_qdrant(str(path), vector_store=store)

    assert result["total"] == 1
    assert len(client.points) == 1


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
        def __init__(self, model_name, revision, local_files_only):
            calls["model_name"] = model_name
            calls["revision"] = revision
            calls["local_files_only"] = local_files_only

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
