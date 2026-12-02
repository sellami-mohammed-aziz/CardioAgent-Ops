from collections.abc import Mapping
from typing import Any, Dict

from app.chunking import CHUNKER_VERSION, ChunkingError


def adapt_chunk(chunk: Mapping[str, Any]) -> Dict[str, Any]:
    """Map a validated chunk to the VectorStoreManager document contract."""
    if not isinstance(chunk, Mapping):
        raise ChunkingError("Chunk must be a mapping")

    chunk_id = chunk.get("chunk_id")
    title = chunk.get("document_title")
    content = chunk.get("content")
    keywords = chunk.get("keywords", [])

    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ChunkingError("Chunk must have a non-empty chunk_id")
    if title is not None and not isinstance(title, str):
        raise ChunkingError("Chunk document_title must be a string or null")
    if not isinstance(content, str) or not content.strip():
        raise ChunkingError("Chunk content must be a non-empty string")
    if keywords is not None and (
        not isinstance(keywords, list)
        or not all(isinstance(keyword, str) for keyword in keywords)
    ):
        raise ChunkingError("Chunk keywords must be a list of strings or null")

    adapted = dict(chunk)
    adapted.update(
        {
            "id": chunk_id,
            "title": title if title is not None else "",
            "record_type": "chunk",
            "chunking_version": CHUNKER_VERSION,
        }
    )
    return adapted
