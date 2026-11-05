import json
import logging
import os
import uuid
import numpy as np
from typing import List, Dict, Any, Optional

from app.config import settings
from app.embeddings import EmbeddingEngine

logger = logging.getLogger("vector-db.vector_store")

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels
    HAS_QDRANT = True
except ImportError:
    HAS_QDRANT = False
    logger.warning("qdrant-client not found in local environment. Running in lightweight Qdrant-Memory emulation mode.")


class VectorStoreManager:
    def __init__(self):
        self.embedding_engine = EmbeddingEngine()
        self.collection_name = settings.collection_name
        self.points_db: List[Dict[str, Any]] = []  # Fallback memory store if qdrant-client not installed
        
        if HAS_QDRANT:
            self.client = self._init_qdrant_client()
            self._init_collection()
        else:
            self.client = None

        self._seed_default_dataset()

    def _init_qdrant_client(self) -> Any:
        if settings.qdrant_in_memory:
            logger.info("Initializing Qdrant client in memory...")
            return QdrantClient(":memory:")
        else:
            logger.info(f"Connecting to Qdrant server at {settings.qdrant_host}:{settings.qdrant_port}...")
            return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)

    def _init_collection(self):
        if not HAS_QDRANT:
            return
        try:
            collections = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in collections:
                logger.info(f"Creating Qdrant collection '{self.collection_name}' with COSINE distance...")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=qmodels.VectorParams(
                        size=self.embedding_engine.dimension,
                        distance=qmodels.Distance.COSINE
                    )
                )
                logger.info("Collection created successfully.")
            else:
                logger.info(f"Collection '{self.collection_name}' already exists.")
        except Exception as e:
            logger.error(f"Error initializing Qdrant collection: {e}")
            raise

    def _seed_default_dataset(self):
        try:
            count = self.get_vector_count()
            if count == 0 and os.path.exists(settings.data_path):
                logger.info(f"Seeding default ESC guidelines dataset from {settings.data_path}...")
                with open(settings.data_path, "r", encoding="utf-8") as f:
                    documents = json.load(f)
                self.add_documents(documents)
                logger.info(f"Successfully seeded {len(documents)} ESC clinical guidelines into Qdrant store.")
        except Exception as e:
            logger.warning(f"Failed to seed default ESC dataset: {e}")

    def add_documents(self, documents: List[Dict[str, Any]]) -> int:
        points = []
        for doc in documents:
            doc_id = doc.get("id", str(uuid.uuid4()))
            text_to_embed = f"{doc.get('title', '')} {doc.get('content', '')} {' '.join(doc.get('keywords', []))}"
            vector = self.embedding_engine.embed_text(text_to_embed)
            
            payload = {
                "id": doc_id,
                "title": doc.get("title", ""),
                "content": doc.get("content", ""),
                "source": doc.get("source", "Société Européenne de Cardiologie (ESC)"),
                "category": doc.get("category", "Général"),
                "keywords": doc.get("keywords", [])
            }

            if HAS_QDRANT:
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc_id))
                points.append(
                    qmodels.PointStruct(
                        id=point_id,
                        vector=vector,
                        payload=payload
                    )
                )
            
            # Store in internal list for fallback memory search
            self.points_db.append({"id": doc_id, "vector": vector, "payload": payload})

        if HAS_QDRANT and points:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
        return len(documents)

    def search_similarity(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        query_vector = self.embedding_engine.embed_text(query)
        
        if HAS_QDRANT:
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k
            )
            results = []
            for hit in search_results:
                doc = dict(hit.payload)
                doc["score"] = float(round(hit.score, 4))
                results.append(doc)
            return results

        # Fallback Cosine Similarity calculation
        q_vec = np.array(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        
        scored_docs = []
        for point in self.points_db:
            doc_vec = np.array(point["vector"], dtype=np.float32)
            d_norm = np.linalg.norm(doc_vec)
            if q_norm > 0 and d_norm > 0:
                score = float(np.dot(q_vec, doc_vec) / (q_norm * d_norm))
            else:
                score = 0.0
            
            doc = dict(point["payload"])
            doc["score"] = round(score, 4)
            scored_docs.append(doc)

        scored_docs.sort(key=lambda x: x["score"], reverse=True)
        return scored_docs[:top_k]

    def get_vector_count(self) -> int:
        if HAS_QDRANT:
            try:
                info = self.client.get_collection(collection_name=self.collection_name)
                return info.points_count or 0
            except Exception:
                pass
        return len(self.points_db)

    def get_all_documents(self) -> List[Dict[str, Any]]:
        if HAS_QDRANT:
            try:
                records, _ = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=100,
                    with_payload=True,
                    with_vectors=False
                )
                return [r.payload for r in records if r.payload]
            except Exception as e:
                logger.error(f"Error listing documents: {e}")
        return [p["payload"] for p in self.points_db]
