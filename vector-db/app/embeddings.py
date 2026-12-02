import logging
from typing import Any, List, Optional

from app.config import settings

logger = logging.getLogger("vector-db.embeddings")


class EmbeddingEngine:
    def __init__(
        self,
        model_name: str = settings.embedding_model_name,
        model_revision: str = settings.embedding_model_revision,
        dimension: int = settings.vector_dimension,
    ):
        self.model_name = model_name
        self.model_revision = model_revision
        self.dimension = dimension
        self.model: Optional[Any] = None

    def ensure_model(self) -> Any:
        if self.model is not None:
            return self.model

        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self.model_name,
                revision=self.model_revision,
                local_files_only=True,
                device="cpu",
            )
        except Exception as exc:
            logger.exception("Could not load the configured local embedding model")
            raise RuntimeError(
                f"Embedding model '{self.model_name}' revision "
                f"'{self.model_revision}' is unavailable locally"
            ) from exc

        model_dimension = model.get_sentence_embedding_dimension()
        if model_dimension != self.dimension:
            raise ValueError(
                f"Embedding model '{self.model_name}' has dimension "
                f"{model_dimension}; expected {self.dimension}"
            )

        self.model = model
        logger.info(
            "Loaded local embedding model '%s' revision '%s' with dimension %s",
            self.model_name,
            self.model_revision,
            self.dimension,
        )
        return model

    def embed_text(self, text: str) -> List[float]:
        """Generates a L2-normalized vector embedding for cosine similarity."""
        vector = self.ensure_model().encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vector.tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        vectors = self.ensure_model().encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vectors.tolist()
