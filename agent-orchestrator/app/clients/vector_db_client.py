import asyncio
import logging
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger("agent-orchestrator.vector_db_client")


class VectorDBClient:
    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or settings.vector_db_url).rstrip("/")
        self.client = QdrantClient(
            url=self.base_url,
            timeout=settings.timeout_seconds,
        )
        self.embedding_model: Optional[SentenceTransformer] = None

    async def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Embeds a text query and searches the configured Qdrant collection."""
        if settings.mock_mode:
            return self._mock_search(query, top_k)

        try:
            return await asyncio.to_thread(self._search_sync, query, top_k)
        except Exception as exc:
            logger.exception("Qdrant search failed")
            raise RuntimeError("Qdrant search failed") from exc

    def _search_sync(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        collection_name = settings.collection_name
        if not self.client.collection_exists(collection_name):
            raise RuntimeError(
                f"Qdrant collection '{collection_name}' is not initialized; "
                "run the vector-db-init job"
            )
        collection = self.client.get_collection(collection_name)
        vectors = collection.config.params.vectors
        if not isinstance(vectors, models.VectorParams):
            raise ValueError(
                f"Qdrant collection '{collection_name}' must use unnamed vectors"
            )
        if vectors.size != settings.vector_dimension:
            raise ValueError(
                f"Qdrant collection '{collection_name}' has dimension "
                f"{vectors.size}; expected {settings.vector_dimension}"
            )
        if vectors.distance != models.Distance.COSINE:
            raise ValueError(
                f"Qdrant collection '{collection_name}' uses distance "
                f"{vectors.distance}; expected COSINE"
            )

        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(
                settings.embedding_model_name,
                revision=settings.embedding_model_revision,
                local_files_only=True,
                device="cpu",
            )
            model_dimension = self.embedding_model.get_sentence_embedding_dimension()
            if model_dimension != settings.vector_dimension:
                raise ValueError(
                    f"Embedding model '{settings.embedding_model_name}' has dimension "
                    f"{model_dimension}; expected {settings.vector_dimension}"
                )

        query_vector = self.embedding_model.encode(
            query,
            normalize_embeddings=True,
        ).tolist()
        if len(query_vector) != settings.vector_dimension:
            raise ValueError(
                f"Query embedding has dimension {len(query_vector)}; "
                f"expected {settings.vector_dimension}"
            )

        response = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="record_type",
                        match=models.MatchValue(value="chunk"),
                    )
                ]
            ),
        )
        documents = []
        for point in response.points:
            payload = dict(point.payload or {})
            payload.pop("_cardioagent_embedding_fingerprint", None)
            payload.pop("_cardioagent_document_fingerprint", None)
            payload.setdefault("id", str(point.id))
            payload["score"] = float(point.score)
            documents.append(payload)
        return documents

    def _mock_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return static mock documents; their scores are synthetic, not Qdrant scores."""
        mock_docs = [
            {
                "id": "esc-2021-vhd-01",
                "title": "Directives ESC 2021 - Auscultation des Souffles Cardiaques",
                "content": "Un souffle holo-systolique apexien irradiant vers l'aisselle est l'une des caractéristiques cliniques majeures de l'insuffisance mitrale. L'examen phonocardiographique complémentaire permet de quantifier l'amplitude B1-B2.",
                "source": "ESC Clinical Practice Guidelines 2021",
                "score": 0.92,
            },
            {
                "id": "esc-2021-vhd-02",
                "title": "Directives ESC 2021 - Examen Clinique Cardiaque & Auscultation PCG",
                "content": "Les anomalies acoustiques du premier bruit (B1) et l'apparition de B3 ou B4 nécessitent une confirmation systématique par Échocardiographie Transthoracique (ETT).",
                "source": "ESC European Heart Journal 2021",
                "score": 0.87,
            },
            {
                "id": "esc-2021-vhd-03",
                "title": "Recommandations Diagnostic Différentiel Bruits Cardiaques",
                "content": "Distinction entre souffle innocent (anfonctionnel) et souffle pathologique : les bruits diastoliques ou holosystoliques > grade 2/6 sont fortement prédictifs d'une lésion valvulaire sous-jacente.",
                "source": "Société Européenne de Cardiologie",
                "score": 0.81,
            },
        ]
        return mock_docs[:top_k]
