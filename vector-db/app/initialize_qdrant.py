import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.vector_store import VectorStoreManager

logger = logging.getLogger("vector-db.initialize_qdrant")


def load_documents(data_path: str) -> List[Dict[str, Any]]:
    with Path(data_path).open("r", encoding="utf-8") as data_file:
        documents = json.load(data_file)

    if not isinstance(documents, list) or not documents:
        raise ValueError("ESC data file must contain a non-empty JSON list")

    seen_ids = set()
    for index, document in enumerate(documents):
        if not isinstance(document, dict):
            raise ValueError(f"ESC document at index {index} must be a JSON object")
        document_id = document.get("id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(
                f"ESC document at index {index} must have a non-empty string id"
            )
        if document_id in seen_ids:
            raise ValueError(f"Duplicate ESC document id '{document_id}'")
        seen_ids.add(document_id)
        if not isinstance(document.get("title"), str) or not isinstance(
            document.get("content"), str
        ):
            raise ValueError(
                f"ESC document '{document_id}' must have string title and content"
            )

    return documents


def initialize_qdrant(
    data_path: Optional[str] = None,
    vector_store: Optional[VectorStoreManager] = None,
) -> Dict[str, int]:
    documents = load_documents(data_path or settings.data_path)
    store = vector_store if vector_store is not None else VectorStoreManager()
    return store.index_documents(documents)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        result = initialize_qdrant()
    except Exception:
        logger.exception("Qdrant ESC initialization failed")
        return 1

    logger.info(
        "Qdrant ESC initialization complete: indexed=%s updated=%s skipped=%s total=%s",
        result["indexed"],
        result["updated"],
        result["skipped"],
        result["total"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
