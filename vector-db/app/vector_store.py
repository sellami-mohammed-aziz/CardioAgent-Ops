import hashlib
import json
import logging
import uuid
from typing import Any, Dict, List, Optional, Sequence

from app.config import settings
from app.embeddings import EmbeddingEngine
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

logger = logging.getLogger("vector-db.vector_store")
EMBEDDING_FINGERPRINT_FIELD = "_cardioagent_embedding_fingerprint"
DOCUMENT_FINGERPRINT_FIELD = "_cardioagent_document_fingerprint"


class VectorStoreManager:
    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        embedding_engine: Optional[EmbeddingEngine] = None,
    ):
        self.embedding_engine = (
            embedding_engine if embedding_engine is not None else EmbeddingEngine()
        )
        self.collection_name = settings.collection_name
        self.client = client if client is not None else self._init_qdrant_client()

    def _init_qdrant_client(self) -> QdrantClient:
        logger.info(
            "Configuring Qdrant client for %s:%s",
            settings.qdrant_host,
            settings.qdrant_port,
        )
        return QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key or None,
        )

    def check_connection(self) -> None:
        self.client.get_collections()

    def ensure_collection(self) -> None:
        collection_names = {
            collection.name
            for collection in self.client.get_collections().collections
        }
        if self.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=settings.vector_dimension,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection '%s'", self.collection_name)

        collection = self.client.get_collection(self.collection_name)
        vectors = collection.config.params.vectors
        if not isinstance(vectors, qmodels.VectorParams):
            raise ValueError(
                f"Qdrant collection '{self.collection_name}' must use unnamed vectors"
            )
        if vectors.size != settings.vector_dimension:
            raise ValueError(
                f"Qdrant collection '{self.collection_name}' has dimension "
                f"{vectors.size}; expected {settings.vector_dimension}"
            )
        if vectors.distance != qmodels.Distance.COSINE:
            raise ValueError(
                f"Qdrant collection '{self.collection_name}' uses distance "
                f"{vectors.distance}; expected COSINE"
            )

    @staticmethod
    def prepare_text(document: Dict[str, Any]) -> str:
        title = document.get("title", "")
        content = document.get("content", "")
        keywords = document.get("keywords") or []
        if not isinstance(title, str) or not isinstance(content, str):
            raise ValueError("Document title and content must be strings")
        if not isinstance(keywords, list) or not all(
            isinstance(keyword, str) for keyword in keywords
        ):
            raise ValueError("Document keywords must be a list of strings")
        return f"{title} {content} {' '.join(keywords)}".strip()

    def _embedding_fingerprint(self, prepared_text: str) -> str:
        model_identity = (
            f"{self.embedding_engine.model_name}\0"
            f"{self.embedding_engine.model_revision}\0"
            f"{settings.vector_dimension}\0"
        )
        return hashlib.sha256(
            f"{model_identity}{prepared_text}".encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _document_fingerprint(payload: Dict[str, Any]) -> str:
        canonical_payload = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

    @staticmethod
    def point_id_for_document(document_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, document_id))

    def index_documents(self, documents: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        if not documents:
            raise ValueError("No documents were provided for indexing")

        prepared_documents = []
        seen_ids = set()
        for doc in documents:
            if not isinstance(doc, dict):
                raise ValueError("Each document must be a JSON object")
            document_id = doc.get("id")
            if document_id is None:
                document_id = str(uuid.uuid4())
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("Each document must have a non-empty string id")
            if document_id in seen_ids:
                raise ValueError(f"Duplicate document id '{document_id}'")
            seen_ids.add(document_id)

            prepared_text = self.prepare_text(doc)
            point_payload = dict(doc)
            point_payload.setdefault(
                "source",
                "Société Européenne de Cardiologie (ESC)",
            )
            point_payload.setdefault("category", "Général")
            point_payload.setdefault("keywords", [])
            prepared_documents.append(
                {
                    "document_id": document_id,
                    "point_id": self.point_id_for_document(document_id),
                    "prepared_text": prepared_text,
                    "embedding_fingerprint": self._embedding_fingerprint(
                        prepared_text
                    ),
                    "document_fingerprint": self._document_fingerprint(
                        point_payload
                    ),
                    "payload": point_payload,
                }
            )

        self.check_connection()
        self.embedding_engine.ensure_model()
        self.ensure_collection()

        point_ids = [document["point_id"] for document in prepared_documents]
        existing_points = self.client.retrieve(
            collection_name=self.collection_name,
            ids=point_ids,
            with_payload=True,
            with_vectors=False,
        )
        existing_by_id = {str(point.id): point for point in existing_points}
        points_to_upsert = []
        updated_count = 0

        for document in prepared_documents:
            document_id = document["document_id"]
            point_id = document["point_id"]
            embedding_fingerprint = document["embedding_fingerprint"]
            document_fingerprint = document["document_fingerprint"]
            existing = existing_by_id.get(point_id)
            existing_payload = existing.payload if existing is not None else None
            if (
                existing_payload
                and existing_payload.get(EMBEDDING_FINGERPRINT_FIELD)
                == embedding_fingerprint
            ):
                if (
                    existing_payload.get(DOCUMENT_FINGERPRINT_FIELD)
                    != document_fingerprint
                ):
                    payload = {
                        **document["payload"],
                        EMBEDDING_FINGERPRINT_FIELD: embedding_fingerprint,
                        DOCUMENT_FINGERPRINT_FIELD: document_fingerprint,
                    }
                    self.client.set_payload(
                        collection_name=self.collection_name,
                        points=[point_id],
                        payload=payload,
                        wait=True,
                    )
                    updated_count += 1
                continue

            vector = self.embedding_engine.embed_text(document["prepared_text"])
            if len(vector) != settings.vector_dimension:
                raise ValueError(
                    f"Embedding for document '{document_id}' has dimension "
                    f"{len(vector)}; expected {settings.vector_dimension}"
                )
            payload = {
                **document["payload"],
                EMBEDDING_FINGERPRINT_FIELD: embedding_fingerprint,
                DOCUMENT_FINGERPRINT_FIELD: document_fingerprint,
            }
            points_to_upsert.append(
                qmodels.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        retired_count = self._retire_stale_chunks(prepared_documents)
        if retired_count:
            logger.info("Marked %s superseded chunks as inactive", retired_count)

        if points_to_upsert:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points_to_upsert,
                wait=True,
            )
        self._verify_indexed_documents(prepared_documents)

        indexed_count = len(points_to_upsert)
        return {
            "indexed": indexed_count,
            "updated": updated_count,
            "skipped": len(documents) - indexed_count - updated_count,
            "total": len(documents),
        }

    def _verify_indexed_documents(
        self,
        documents: Sequence[Dict[str, Any]],
    ) -> None:
        point_ids = [document["point_id"] for document in documents]
        indexed_points = self.client.retrieve(
            collection_name=self.collection_name,
            ids=point_ids,
            with_payload=True,
            with_vectors=False,
        )
        indexed_by_id = {str(point.id): point for point in indexed_points}
        for document in documents:
            document_id = document["document_id"]
            point_id = document["point_id"]
            point = indexed_by_id.get(point_id)
            if (
                point is None
                or not point.payload
                or point.payload.get(EMBEDDING_FINGERPRINT_FIELD)
                != document["embedding_fingerprint"]
                or point.payload.get(DOCUMENT_FINGERPRINT_FIELD)
                != document["document_fingerprint"]
            ):
                raise RuntimeError(
                    f"Qdrant verification failed for document '{document_id}'"
                )

    def _retire_stale_chunks(
        self,
        documents: Sequence[Dict[str, Any]],
    ) -> int:
        chunks_by_document: Dict[str, set] = {}
        for document in documents:
            payload = document["payload"]
            if payload.get("record_type") != "chunk":
                continue
            source_id = payload.get("document_id")
            if isinstance(source_id, str) and source_id:
                chunks_by_document.setdefault(source_id, set()).add(
                    document["point_id"]
                )

        retired_ids = []
        for source_id, active_point_ids in chunks_by_document.items():
            scroll_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="record_type",
                        match=qmodels.MatchValue(value="chunk"),
                    ),
                    qmodels.FieldCondition(
                        key="document_id",
                        match=qmodels.MatchValue(value=source_id),
                    ),
                ]
            )
            offset = None
            while True:
                points, offset = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=scroll_filter,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                retired_ids.extend(
                    str(point.id)
                    for point in points
                    if str(point.id) not in active_point_ids
                )
                if offset is None:
                    break

        for start in range(0, len(retired_ids), 256):
            self.client.set_payload(
                collection_name=self.collection_name,
                points=retired_ids[start : start + 256],
                payload={"record_type": "stale_chunk"},
                wait=True,
            )
        return len(retired_ids)

    def add_documents(self, documents: List[Dict[str, Any]]) -> int:
        result = self.index_documents(documents)
        return result["total"]

    def search_similarity(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        query_vector = self.embedding_engine.embed_text(query)
        search_results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            query_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="record_type",
                        match=qmodels.MatchValue(value="chunk"),
                    )
                ]
            ),
        )
        results = []
        for hit in search_results.points:
            doc = dict(hit.payload or {})
            doc.pop(EMBEDDING_FINGERPRINT_FIELD, None)
            doc.pop(DOCUMENT_FINGERPRINT_FIELD, None)
            doc["score"] = float(round(hit.score, 4))
            results.append(doc)
        return results

    def get_vector_count(self) -> int:
        info = self.client.get_collection(collection_name=self.collection_name)
        return info.points_count or 0

    def get_all_documents(self) -> List[Dict[str, Any]]:
        records, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=100,
            with_payload=True,
            with_vectors=False,
        )
        documents = []
        for record in records:
            if record.payload:
                payload = dict(record.payload)
                payload.pop(EMBEDDING_FINGERPRINT_FIELD, None)
                payload.pop(DOCUMENT_FINGERPRINT_FIELD, None)
                documents.append(payload)
        return documents
