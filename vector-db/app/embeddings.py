import logging
import numpy as np
from typing import List
from app.config import settings

logger = logging.getLogger("vector-db.embeddings")

class EmbeddingEngine:
    def __init__(self, model_name: str = settings.embedding_model_name):
        self.model_name = model_name
        self.model = None
        self.dimension = settings.vector_dimension
        self._init_model()

    def _init_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading SentenceTransformer model '{self.model_name}'...")
            self.model = SentenceTransformer(self.model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"SentenceTransformer loaded successfully. Embedding dimension: {self.dimension}")
        except Exception as e:
            logger.warning(f"Could not load SentenceTransformer ({e}). Using normalized TF-IDF/Hash embedding engine.")
            self.model = None

    def embed_text(self, text: str) -> List[float]:
        """Generates a L2-normalized vector embedding for cosine similarity."""
        if self.model is not None:
            vector = self.model.encode(text, convert_to_numpy=True)
            # L2 normalize for exact cosine similarity
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
            return vector.tolist()
        
        # Fallback hash-based TF-IDF vectorizer (deterministic & 384-dimensional)
        return self._fallback_embed(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        if self.model is not None:
            vectors = self.model.encode(texts, convert_to_numpy=True)
            normalized = []
            for vec in vectors:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                normalized.append(vec.tolist())
            return normalized
        return [self._fallback_embed(t) for t in texts]

    def _fallback_embed(self, text: str) -> List[float]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        words = text.lower().split()
        for word in words:
            idx = abs(hash(word)) % self.dimension
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()
