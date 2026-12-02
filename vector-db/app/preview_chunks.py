import json
from pathlib import Path
from typing import Any, Dict

from app.chunking import ChunkingError, MedicalDocumentChunker
from app.config import settings


def build_preview(
    data_path: str = settings.data_path,
) -> Dict[str, Any]:
    with Path(data_path).open("r", encoding="utf-8") as data_file:
        documents = json.load(data_file)
    if not isinstance(documents, list) or not documents:
        raise ChunkingError("Corpus file must contain a non-empty JSON list")

    chunker = MedicalDocumentChunker()
    batch = chunker.chunk_documents(documents)
    preview = batch.to_dict()
    preview["tokenizer_identity"] = chunker.tokenizer_identity
    return preview


def main() -> int:
    preview = build_preview()
    print(json.dumps(preview, ensure_ascii=False, indent=2))
    return 0 if preview["fully_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
