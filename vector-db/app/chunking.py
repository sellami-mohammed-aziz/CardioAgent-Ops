from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from collections import Counter
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from app.config import settings

MAX_EMBEDDING_TOKENS = 256
DEFAULT_TARGET_TOKENS = 200
DEFAULT_OVERLAP_TOKENS = 25
CHUNKER_VERSION = "medical-sentence-chunker-v4"

_SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9«“\"(])"
)
_LIST_ITEM = re.compile(r"^\s*(?:(?:\(\d+\))|(?:\d+[.)])|[-*+•‣▪])\s+")
_TABLE_SEPARATOR_CELL = re.compile(r"^:?-{3,}:?$")
_FOOTNOTE_DEFINITION = re.compile(r"^\s{0,3}\[\^([^\]]+)\]:\s*(.*)$")
_FOOTNOTE_REFERENCE = re.compile(r"(?<!\\)\[\^([^\]]+)\]")
_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_CONDITION_LEAD = re.compile(
    r"^(?:"
    r"(?:(?:uniquement|seulement)\s+(?:chez|pour)\b)|"
    r"uniquement\b|seulement\b|"
    r"chez\s+les?\s+patients?(?:\s+(?:présentant|atteints?|ayant))?\b|"
    r"pour\s+les\s+patients?\b|"
    r"en\s+présence\s+de\b|"
    r"en\s+l['’]absence\s+de\b|en\s+absence\s+de\b|"
    r"en\s+cas\s+de\b|"
    r"à\s+condition\s+que\b|"
    r"lorsque\b|lorsqu['’]\b|si\b"
    r")",
    re.IGNORECASE,
)
_EXCEPTION_LEAD = re.compile(
    r"^(?:sauf\b|à\s+l['’]exception\s+de\b|excepté\b|hors\b)",
    re.IGNORECASE,
)
_LIMITING_LANGUAGE = re.compile(
    r"(?:"
    r"\bn['’]\w+.{0,40}\b(?:pas|plus|jamais|aucun|aucune)\b|"
    r"\bne\b.{0,60}\b(?:pas|plus|jamais|aucun|aucune)\b|"
    r"\bcontre[- ]indiqu\w*|"
    r"\bnon\s+recommand\w*|"
    r"\bexclu\w*|"
    r"\bà\s+éviter\b|"
    r"\bsauf\b|\bexception\b"
    r")",
    re.IGNORECASE,
)
_ANAPHORIC_START = re.compile(
    r"^(?:(?:toutefois|cependant|néanmoins|en\s revanche)\s*,?\s*)?"
    r"(?:il|elle|ils|elles|ce\s+traitement|cette\s+recommandation|"
    r"le\s+traitement|la\s+recommandation|l['’]administration|"
    r"celle[- ]ci|celui[- ]ci|ces\s+patients?|ces\s+derniers)\b",
    re.IGNORECASE,
)
_CONTEXTUAL_INTRODUCTION = re.compile(
    r"^(?:dans|pour|parmi|au\s+sein\s+de|en\s+ce\s+qui\s+concerne)\s+"
    r"(?:ce|cette|ces|la|le|les|un|une)\b",
    re.IGNORECASE,
)
_DIRECT_LIMITER_START = re.compile(
    r"^(?:ne\s+pas\s+administr\w*|contre[- ]indiqu\w*|"
    r"à\s+éviter\b|interdit\w*)",
    re.IGNORECASE,
)
_RECOMMENDATION_LANGUAGE = re.compile(
    r"\b(?:"
    r"administr\w*|recommand\w*|prescri\w*|init\w*|propos\w*|"
    r"envisag\w*|indiqu\w*|réalis\w*|effectu\w*|utilis\w*|"
    r"surveill\w*|éviter|évitez|doit|devrait"
    r")\b",
    re.IGNORECASE,
)
_ANTECEDENT_LANGUAGE = re.compile(
    r"\b(?:recommand\w*|traitement|administr\w*|patients?|indiqu\w*|"
    r"envisag\w*|thérap\w*)\b",
    re.IGNORECASE,
)
_TOKENIZER_PROBES = (
    "Cardiaque 2021",
    "Ne pas administrer si indiqué.",
    "Échographie: αβ",
)


class Tokenizer(Protocol):
    name_or_path: str
    init_kwargs: Dict[str, Any]

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = False,
    ) -> Sequence[int]: ...


@dataclass(frozen=True)
class SemanticUnit:
    paragraph_index: int
    text: str
    separator_before: str
    kind: str
    structure_id: Optional[str] = None
    context: str = ""
    notes: str = ""
    table_notes: str = ""
    footnote_refs: Tuple[str, ...] = ()
    table_context_refs: Tuple[str, ...] = ()
    table_reference_lines: Tuple[str, ...] = ()
    heading_context: str = ""
    footnote_notes: Tuple[Tuple[str, str], ...] = ()


class ChunkingError(ValueError):
    """Raised when input or processing prevents safe chunking."""

    status = "technical_error"


class ChunkingTokenizerError(ChunkingError):
    """Raised when the local tokenizer or encoder configuration is unusable."""


class ChunkingReviewRequired(ValueError):
    """Raised when source relationships require an explicit human decision."""

    status = "review_required"

    def __init__(self, review_items: Sequence[Dict[str, Any]]):
        if not review_items:
            raise ChunkingError("Manual review requires at least one review item")
        self.review_items = [
            {**item, "status": self.status}
            for item in review_items
        ]
        first_reason = (
            self.review_items[0].get("reason", "Unspecified source ambiguity")
            if self.review_items
            else "Unspecified source ambiguity"
        )
        super().__init__(f"Manual review required: {first_reason}")


@dataclass(frozen=True)
class DocumentChunkingResult:
    document_index: int
    document_id: Optional[str]
    status: str
    chunks: Tuple[Dict[str, Any], ...] = ()
    review_items: Tuple[Dict[str, Any], ...] = ()
    error: Optional[ChunkingError] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "document_index": self.document_index,
            "document_id": self.document_id,
            "status": self.status,
            "chunks": list(self.chunks),
            "review_items": list(self.review_items),
        }
        if self.error is not None:
            result["error"] = {
                "type": type(self.error).__name__,
                "message": str(self.error),
            }
        return result


@dataclass(frozen=True)
class BatchChunkingResult:
    documents: Tuple[DocumentChunkingResult, ...]
    status: str
    complete: bool = True

    @classmethod
    def from_documents(
        cls,
        documents: Sequence[DocumentChunkingResult],
    ) -> "BatchChunkingResult":
        statuses = {document.status for document in documents}
        if statuses == {"valid"}:
            status = "valid"
        elif "technical_error" in statuses and "review_required" in statuses:
            status = "mixed"
        elif "technical_error" in statuses:
            status = "technical_error"
        else:
            status = "review_required"
        return cls(tuple(documents), status)

    @property
    def fully_valid(self) -> bool:
        return bool(self.documents) and self.status == "valid" and self.complete

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "complete": self.complete,
            "fully_valid": self.fully_valid,
            "documents": [document.to_dict() for document in self.documents],
        }


def load_local_tokenizer(
    model_name: str = settings.embedding_model_name,
    model_revision: str = settings.embedding_model_revision,
) -> Tokenizer:
    """Load the configured model tokenizer from cache only; never download it."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ChunkingTokenizerError(
            "The transformers package is required to count model tokens"
        ) from exc

    try:
        return AutoTokenizer.from_pretrained(
            model_name,
            revision=model_revision,
            local_files_only=True,
            use_fast=True,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise ChunkingTokenizerError(
            f"Tokenizer '{model_name}' revision '{model_revision}' "
            "is unavailable in the local cache"
        ) from exc


def normalize_text(text: str) -> str:
    """Apply NFC/LF normalization, collapse spaces, preserve table tabs, trim lines."""
    if not isinstance(text, str):
        raise ChunkingError("Document content must be a string")

    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = []
    for line in text.split("\n"):
        if "\t" in line:
            lines.append(
                "\t".join(
                    re.sub(r"[^\S\t\n]+", " ", cell).strip()
                    for cell in line.split("\t")
                )
            )
        else:
            lines.append(re.sub(r"[^\S\n]+", " ", line).strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def compose_embedding_text(chunk: Dict[str, Any]) -> str:
    """Compose the text without emitting a string representation of a null title."""
    title = chunk.get("document_title", chunk.get("title", ""))
    content = chunk.get("content", "")
    keywords = chunk.get("keywords") or []
    if title is None:
        title = ""
    if not isinstance(title, str) or not isinstance(content, str):
        raise ChunkingError("Chunk title and content must be strings")
    if not isinstance(keywords, list) or not all(
        isinstance(keyword, str) for keyword in keywords
    ):
        raise ChunkingError("Chunk keywords must be a list of strings")
    return f"{title} {content} {' '.join(keywords)}".strip()


def _cached_local_file(model_name: str, filename: str, revision: str) -> Optional[Path]:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError as exc:
        raise ChunkingTokenizerError(
            "huggingface_hub is required to identify the local model files"
        ) from exc

    try:
        cached_path = try_to_load_from_cache(
            model_name,
            filename,
            revision=revision,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise ChunkingTokenizerError(
            f"Could not resolve cached file '{filename}' for '{model_name}'"
        ) from exc

    if not isinstance(cached_path, str):
        return None
    path = Path(cached_path)
    return path if path.is_file() else None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source_file:
            for block in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise ChunkingTokenizerError(
            f"Could not read local model asset '{path.name}'"
        ) from exc
    return digest.hexdigest()


def _local_encoder_configuration(
    model_name: str,
    model_revision: str,
    tokenizer: Tokenizer,
) -> Dict[str, Any]:
    sentence_config_path = _cached_local_file(
        model_name,
        "sentence_bert_config.json",
        model_revision,
    )
    model_config_path = _cached_local_file(
        model_name,
        "config.json",
        model_revision,
    )
    if sentence_config_path is None or model_config_path is None:
        raise ChunkingTokenizerError(
            "The local Sentence-Transformers encoder configuration is incomplete"
        )

    try:
        sentence_config = json.loads(
            sentence_config_path.read_text(encoding="utf-8")
        )
        model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ChunkingTokenizerError(
            "The local encoder configuration is invalid"
        ) from exc
    if not isinstance(sentence_config, dict) or not isinstance(model_config, dict):
        raise ChunkingTokenizerError(
            "The local encoder configuration must contain JSON objects"
        )

    sentence_limit = sentence_config.get("max_seq_length")
    model_limit = model_config.get("max_position_embeddings")
    tokenizer_limit = getattr(tokenizer, "model_max_length", None)
    limits = []
    for label, value in (
        ("sentence-transformers max_seq_length", sentence_limit),
        ("encoder max_position_embeddings", model_limit),
        ("tokenizer model_max_length", tokenizer_limit),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            if label == "tokenizer model_max_length":
                continue
            raise ChunkingTokenizerError(
                f"Could not verify {label} from local files"
            )
        if value < 1_000_000:
            limits.append(value)
    if len(limits) < 2:
        raise ChunkingTokenizerError(
            "Could not establish the local encoder token limit"
        )

    encoder_max_tokens = min(limits)
    configuration_files = {
        "sentence_bert_config.json": _file_sha256(sentence_config_path),
        "config.json": _file_sha256(model_config_path),
    }
    return {
        "model": model_name,
        "revision": model_revision,
        "snapshot": sentence_config_path.parent.name,
        "sentence_transformers_max_seq_length": sentence_limit,
        "encoder_max_position_embeddings": model_limit,
        "tokenizer_model_max_length": (
            tokenizer_limit if isinstance(tokenizer_limit, int) else None
        ),
        "effective_max_tokens": encoder_max_tokens,
        "files": configuration_files,
    }


def _local_tokenizer_identity(
    tokenizer: Tokenizer,
    model_name: str,
    model_revision: str,
) -> str:
    asset_names = set(
        getattr(tokenizer, "vocab_files_names", {}).values()
    )
    asset_names.update(
        {
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
        }
    )
    assets: Dict[str, str] = {}
    snapshots = set()
    for filename in sorted(asset_names):
        path = _cached_local_file(model_name, filename, model_revision)
        if path is not None:
            assets[filename] = _file_sha256(path)
            snapshots.add(path.parent.name)

    if not assets:
        raise ChunkingTokenizerError(
            f"No local tokenizer assets found for '{model_name}' revision "
            f"'{model_revision}'"
        )

    backend = getattr(tokenizer, "backend_tokenizer", None)
    try:
        backend_json = backend.to_str() if backend is not None else ""
    except Exception as exc:
        raise ChunkingTokenizerError(
            "Could not inspect the local tokenizer backend"
        ) from exc
    identity_data = {
        "model": model_name,
        "revision": model_revision,
        "snapshots": sorted(snapshots),
        "assets": assets,
        "backend_sha256": hashlib.sha256(
            backend_json.encode("utf-8")
        ).hexdigest()
        if backend_json
        else None,
    }
    serialized = json.dumps(
        identity_data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _in_memory_tokenizer_identity(tokenizer: Tokenizer) -> str:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    try:
        if backend is not None and hasattr(backend, "to_str"):
            behavior = backend.to_str()
        else:
            get_vocab = getattr(tokenizer, "get_vocab", None)
            if callable(get_vocab):
                behavior = json.dumps(
                    get_vocab(),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            else:
                behavior = json.dumps(
                    [
                        list(
                            tokenizer.encode(
                                text,
                                add_special_tokens=True,
                                truncation=False,
                            )
                        )
                        for text in _TOKENIZER_PROBES
                    ],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
    except Exception as exc:
        raise ChunkingTokenizerError(
            "Could not establish an in-memory tokenizer identity"
        ) from exc
    identity_data = {
        "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "name": str(getattr(tokenizer, "name_or_path", type(tokenizer).__name__)),
        "init_kwargs": getattr(tokenizer, "init_kwargs", {}),
        "behavior": behavior,
    }
    serialized = json.dumps(
        identity_data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class MedicalDocumentChunker:
    def __init__(
        self,
        tokenizer: Optional[Tokenizer] = None,
        *,
        target_tokens: Optional[int] = None,
        max_tokens: Optional[int] = None,
        overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    ):
        self.tokenizer = tokenizer if tokenizer is not None else load_local_tokenizer()
        tokenizer_name = str(
            getattr(self.tokenizer, "name_or_path", settings.embedding_model_name)
        )
        tokenizer_kwargs = getattr(self.tokenizer, "init_kwargs", {})
        tokenizer_revision = (
            tokenizer_kwargs.get("_commit_hash")
            if isinstance(tokenizer_kwargs, dict)
            else None
        ) or settings.embedding_model_revision

        if isinstance(getattr(self.tokenizer, "vocab_files_names", None), dict):
            self.tokenizer_identity = _local_tokenizer_identity(
                self.tokenizer,
                tokenizer_name,
                tokenizer_revision,
            )
            self.encoder_configuration = _local_encoder_configuration(
                tokenizer_name,
                tokenizer_revision,
                self.tokenizer,
            )
        else:
            encoder_limit = getattr(self.tokenizer, "encoder_max_tokens", None)
            if (
                isinstance(encoder_limit, bool)
                or not isinstance(encoder_limit, int)
                or encoder_limit <= 0
            ):
                raise ChunkingError(
                    "A supplied tokenizer must expose a verified encoder_max_tokens"
                )
            self.tokenizer_identity = _in_memory_tokenizer_identity(self.tokenizer)
            self.encoder_configuration = {
                "model": tokenizer_name,
                "revision": tokenizer_revision,
                "effective_max_tokens": min(
                    encoder_limit,
                    MAX_EMBEDDING_TOKENS,
                ),
                "configuration_source": "explicit-tokenizer-test-double",
            }

        self.encoder_max_tokens = self.encoder_configuration["effective_max_tokens"]
        if self.encoder_max_tokens > MAX_EMBEDDING_TOKENS:
            self.encoder_max_tokens = MAX_EMBEDDING_TOKENS

        effective_max_tokens = (
            min(MAX_EMBEDDING_TOKENS, self.encoder_max_tokens)
            if max_tokens is None
            else max_tokens
        )
        if (
            isinstance(effective_max_tokens, bool)
            or not isinstance(effective_max_tokens, int)
            or not 1 <= effective_max_tokens <= self.encoder_max_tokens
        ):
            raise ChunkingError(
                "max_tokens must be positive and no greater than the verified "
                f"encoder limit ({self.encoder_max_tokens})"
            )
        effective_target_tokens = (
            min(DEFAULT_TARGET_TOKENS, effective_max_tokens)
            if target_tokens is None
            else target_tokens
        )
        if (
            isinstance(effective_target_tokens, bool)
            or not isinstance(effective_target_tokens, int)
            or not 1 <= effective_target_tokens <= effective_max_tokens
        ):
            raise ChunkingError(
                "target_tokens must be positive and no greater than max_tokens"
            )
        if isinstance(overlap_tokens, bool) or not 0 <= overlap_tokens <= 30:
            raise ChunkingError("overlap_tokens must be between 0 and 30")

        self.target_tokens = effective_target_tokens
        self.max_tokens = effective_max_tokens
        self.overlap_tokens = overlap_tokens
        self.chunking_configuration = {
            "version": CHUNKER_VERSION,
            "tokenizer_identity": self.tokenizer_identity,
            "encoder_configuration": self.encoder_configuration,
            "special_tokens": True,
            "target_tokens": self.target_tokens,
            "max_tokens": self.max_tokens,
            "overlap_tokens": self.overlap_tokens,
        }
        self.chunking_configuration_hash = self._hash_json(
            self.chunking_configuration
        )

    def count_tokens(self, text: str) -> int:
        try:
            token_ids = self.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False,
            )
            return len(token_ids)
        except Exception as exc:
            raise ChunkingTokenizerError(
                f"Tokenizer failed to encode the complete embedding text: {exc}"
            ) from exc

    def chunk_documents(
        self,
        documents: Sequence[Dict[str, Any]],
    ) -> BatchChunkingResult:
        if not isinstance(documents, (list, tuple)) or not documents:
            raise ChunkingError("Documents must be a non-empty list")

        seen_document_ids = set()
        seen_chunk_ids = set()
        results: List[DocumentChunkingResult] = []
        for document_index, document in enumerate(documents):
            if not isinstance(document, dict):
                error = ChunkingError(
                    f"Document at index {document_index} must be a JSON object"
                )
                results.append(
                    DocumentChunkingResult(
                        document_index,
                        None,
                        "technical_error",
                        error=error,
                    )
                )
                continue
            document_id = document.get("document_id", document.get("id"))
            if not isinstance(document_id, str) or not document_id.strip():
                error = ChunkingError(
                    f"Document at index {document_index} must have a non-empty "
                    "document ID"
                )
                results.append(
                    DocumentChunkingResult(
                        document_index,
                        None,
                        "technical_error",
                        error=error,
                    )
                )
                continue
            if document_id in seen_document_ids:
                error = ChunkingError(f"Duplicate document ID '{document_id}'")
                results.append(
                    DocumentChunkingResult(
                        document_index,
                        document_id,
                        "technical_error",
                        error=error,
                    )
                )
                continue
            seen_document_ids.add(document_id)

            try:
                chunks = self.chunk_document(document)
            except ChunkingReviewRequired as exc:
                results.append(
                    DocumentChunkingResult(
                        document_index,
                        document_id,
                        "review_required",
                        review_items=tuple(exc.review_items),
                    )
                )
                continue
            except ChunkingError as exc:
                results.append(
                    DocumentChunkingResult(
                        document_index,
                        document_id,
                        "technical_error",
                        error=exc,
                    )
                )
                continue

            local_chunk_ids = set()
            collision = None
            for chunk in chunks:
                chunk_id = chunk["chunk_id"]
                if chunk_id in seen_chunk_ids or chunk_id in local_chunk_ids:
                    collision = ChunkingError(f"Duplicate chunk ID '{chunk_id}'")
                    break
                local_chunk_ids.add(chunk_id)
            if collision is not None:
                results.append(
                    DocumentChunkingResult(
                        document_index,
                        document_id,
                        "technical_error",
                        error=collision,
                    )
                )
                continue
            seen_chunk_ids.update(local_chunk_ids)
            results.append(
                DocumentChunkingResult(
                    document_index,
                    document_id,
                    "valid",
                    chunks=tuple(chunks),
                )
            )

        return BatchChunkingResult.from_documents(results)

    def chunk_document(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not isinstance(document, dict):
            raise ChunkingError("Document must be a JSON object")

        document_id = document.get("document_id", document.get("id"))
        if not isinstance(document_id, str) or not document_id.strip():
            raise ChunkingError("Document must have a non-empty document_id or id")

        raw_content = document.get("content")
        if not isinstance(raw_content, str):
            raise ChunkingError(f"Document '{document_id}' content must be a string")
        content = normalize_text(raw_content)
        if not content:
            raise ChunkingError(f"Document '{document_id}' has empty content")

        title = document.get("document_title", document.get("title"))
        source = document.get("source")
        category = document.get("category", document.get("guideline_category"))
        keywords = document.get("keywords") or []
        section = document.get("section")
        subsection = document.get("subsection")
        source_status = document.get("source_verification_status", "unverified")
        if source_status == "verified":
            raise ChunkingError(
                "source_verification_status='verified' requires controlled "
                "documentary verification outside the chunker"
            )
        if source_status != "unverified":
            raise ChunkingError(
                f"Document '{document_id}' source_verification_status "
                "must be 'unverified'"
            )

        publication_year, publication_year_status = self._publication_year(
            document,
            title,
            source,
        )
        page_start = document.get("page_start")
        page_end = document.get("page_end")
        if page_start is None and document.get("page") is not None:
            page_start = document["page"]
        if page_end is None and document.get("page") is not None:
            page_end = document["page"]

        if title is not None and not isinstance(title, str):
            raise ChunkingError(
                f"Document '{document_id}' title must be a string or null"
            )
        if source is not None and not isinstance(source, str):
            raise ChunkingError(
                f"Document '{document_id}' source must be a string or null"
            )
        if category is not None and not isinstance(category, str):
            raise ChunkingError(
                f"Document '{document_id}' category must be a string or null"
            )
        if section is not None and not isinstance(section, str):
            raise ChunkingError(
                f"Document '{document_id}' section must be a string or null"
            )
        if subsection is not None and not isinstance(subsection, str):
            raise ChunkingError(
                f"Document '{document_id}' subsection must be a string or null"
            )
        if not isinstance(keywords, list) or not all(
            isinstance(keyword, str) for keyword in keywords
        ):
            raise ChunkingError(f"Document '{document_id}' keywords must be strings")
        if publication_year is not None:
            if (
                isinstance(publication_year, bool)
                or not isinstance(publication_year, int)
            ):
                raise ChunkingError(
                    f"Document '{document_id}' publication_year must be an integer"
                )
            if publication_year_status not in ("verified", "unverified"):
                raise ChunkingError(
                    f"Document '{document_id}' publication_year requires an explicit "
                    "publication_year_verification_status"
                )
        elif publication_year_status is not None and publication_year_status not in (
            "verified",
            "unverified",
        ):
            raise ChunkingError(
                f"Document '{document_id}' has an invalid publication year status"
            )

        for page_value, field in (
            (page_start, "page_start"),
            (page_end, "page_end"),
        ):
            if page_value is not None and (
                isinstance(page_value, bool) or not isinstance(page_value, int)
            ):
                raise ChunkingError(
                    f"Document '{document_id}' {field} must be an integer"
                )
        if (
            page_start is not None
            and page_end is not None
            and page_end < page_start
        ):
            raise ChunkingError(
                f"Document '{document_id}' page_end cannot precede page_start"
            )

        provenance = document.get("provenance")
        if provenance is not None and not isinstance(provenance, dict):
            raise ChunkingError(
                f"Document '{document_id}' provenance must be an object"
            )
        provenance = self._normalize_json_value(provenance)
        canonical_document = {
            "document_id": document_id,
            "document_title": normalize_text(title) if title is not None else None,
            "source": normalize_text(source) if source is not None else None,
            "source_verification_status": source_status,
            "publication_year": publication_year,
            "publication_year_verification_status": publication_year_status,
            "category": normalize_text(category) if category is not None else None,
            "section": normalize_text(section) if section is not None else None,
            "subsection": (
                normalize_text(subsection) if subsection is not None else None
            ),
            "page_start": page_start,
            "page_end": page_end,
            "content": content,
            "keywords": [normalize_text(keyword) for keyword in keywords],
            "provenance": provenance,
        }
        document_hash = self._hash_json(canonical_document)
        unit_groups = self._prepare_unit_groups(
            raw_content,
            content,
            document_id,
            canonical_document,
        )

        chunks = []
        for chunk_index, group in enumerate(unit_groups):
            chunk_content = self._join_units(group)
            if not chunk_content.strip():
                raise ChunkingError(
                    f"Document '{document_id}' produced an empty chunk"
                )
            chunk_hash = self._hash_text(chunk_content)
            chunk = {
                "chunk_id": self._chunk_id(
                    document_id,
                    document_hash,
                    chunk_index,
                    chunk_hash,
                ),
                "document_id": document_id,
                "document_title": canonical_document["document_title"],
                "source": canonical_document["source"],
                "source_verification_status": source_status,
                "publication_year": publication_year,
                "publication_year_verification_status": publication_year_status,
                "category": canonical_document["category"],
                "section": canonical_document["section"],
                "subsection": canonical_document["subsection"],
                "page_start": page_start,
                "page_end": page_end,
                "chunk_index": chunk_index,
                "content": chunk_content,
                "keywords": canonical_document["keywords"],
                "provenance": provenance,
                "document_hash": document_hash,
                "chunk_hash": chunk_hash,
                "tokenizer_identity": self.tokenizer_identity,
                "chunking_configuration_hash": self.chunking_configuration_hash,
                "encoder_max_tokens": self.encoder_max_tokens,
                "token_count": self.count_tokens(
                    compose_embedding_text(
                        {
                            "document_title": canonical_document["document_title"],
                            "content": chunk_content,
                            "keywords": canonical_document["keywords"],
                        }
                    )
                ),
            }
            chunks.append(chunk)

        self._validate_chunks(chunks, document_id)
        return chunks

    def _prepare_unit_groups(
        self,
        raw_content: str,
        content: str,
        document_id: str,
        canonical_document: Dict[str, Any],
    ) -> List[List[SemanticUnit]]:
        try:
            (
                body_content,
                footnote_definitions,
                footnote_reference_locations,
                footnote_review_items,
            ) = self._extract_footnotes(raw_content, document_id)
            paragraphs = [part for part in body_content.split("\n\n") if part]
            units: List[SemanticUnit] = []
            active_headings: List[Tuple[int, str, bool]] = []

            for paragraph_index, paragraph in enumerate(paragraphs):
                segment_lines: List[str] = []
                segment_separator = "\n\n" if paragraph_index else ""
                segment_index = 0

                def flush_segment() -> None:
                    nonlocal segment_lines, active_headings
                    nonlocal segment_separator, segment_index
                    if not segment_lines:
                        return
                    segment = "\n".join(segment_lines)
                    paragraph_units = self._semantic_units(
                        segment,
                        paragraph_index,
                        segment_separator,
                        document_id,
                        structure_prefix=f"{paragraph_index}:{segment_index}",
                    )
                    heading_context = "\n".join(
                        heading_text for _, heading_text, _ in active_headings
                    )
                    units.extend(
                        replace(unit, heading_context=heading_context)
                        for unit in paragraph_units
                    )
                    if paragraph_units:
                        active_headings = [
                            (level, heading, True)
                            for level, heading, _ in active_headings
                        ]
                    segment_lines = []
                    segment_index += 1

                for line in paragraph.split("\n"):
                    heading_match = _MARKDOWN_HEADING.fullmatch(line)
                    if not heading_match:
                        segment_lines.append(line)
                        continue

                    flush_segment()
                    heading_level = len(heading_match.group(1))
                    closed_headings = [
                        heading
                        for heading in active_headings
                        if heading[0] >= heading_level
                    ]
                    empty_headings = [
                        heading_text
                        for _, heading_text, has_body in closed_headings
                        if not has_body
                    ]
                    if empty_headings:
                        raise ChunkingReviewRequired(
                            [
                                {
                                    "document_id": document_id,
                                    "reason": "A Markdown heading has no body before "
                                    "the next heading; its scope cannot be inferred.",
                                    "passage": "\n".join(empty_headings),
                                    "location": {
                                        "paragraph_index": paragraph_index,
                                    },
                                }
                            ]
                        )
                    active_headings = [
                        heading
                        for heading in active_headings
                        if heading[0] < heading_level
                    ]
                    active_headings.append((heading_level, line, False))
                    segment_separator = "\n"

                flush_segment()

            empty_headings = [
                heading_text
                for _, heading_text, has_body in active_headings
                if not has_body
            ]
            if empty_headings:
                raise ChunkingReviewRequired(
                    [
                        {
                            "document_id": document_id,
                            "reason": "A Markdown heading has no body before the "
                            "document ends.",
                            "passage": "\n".join(empty_headings),
                            "location": {"scope": "document_end"},
                        }
                    ]
                )

            units = self._attach_footnotes(
                units,
                footnote_definitions,
                footnote_reference_locations,
                footnote_review_items,
                document_id,
            )
            if not units:
                raise ChunkingReviewRequired(
                    [
                        {
                            "document_id": document_id,
                            "reason": "The document contains headings or footnotes "
                            "but no chunkable body content.",
                            "passage": content,
                            "location": {"paragraph_index": 0},
                        }
                    ]
                )
            units = self._group_related_units(units, document_id)
            return self._group_units(units, canonical_document)
        except ChunkingReviewRequired as exc:
            raise self._restore_original_review_passages(
                exc,
                raw_content,
            ) from exc

    @staticmethod
    def _restore_original_review_passages(
        review: ChunkingReviewRequired,
        raw_content: str,
    ) -> ChunkingReviewRequired:
        normalized_source = normalize_text(raw_content)
        source_mapping: List[Optional[Tuple[int, int]]] = [None] * len(
            normalized_source
        )
        matcher = SequenceMatcher(None, raw_content, normalized_source)
        for tag, source_start, source_end, normalized_start, normalized_end in (
            matcher.get_opcodes()
        ):
            if tag == "equal":
                for offset in range(normalized_end - normalized_start):
                    source_mapping[normalized_start + offset] = (
                        source_start + offset,
                        source_start + offset + 1,
                    )
            elif tag == "replace" and source_start < source_end:
                for offset in range(normalized_end - normalized_start):
                    source_mapping[normalized_start + offset] = (
                        source_start,
                        source_end,
                    )

        restored_items = []
        for original_item in review.review_items:
            item = dict(original_item)
            normalized_passage = normalize_text(str(item.get("passage", "")))
            occurrences = []
            if normalized_passage:
                search_from = 0
                while True:
                    match_at = normalized_source.find(normalized_passage, search_from)
                    if match_at < 0:
                        break
                    occurrences.append(match_at)
                    search_from = match_at + 1

            source_span = None
            if len(occurrences) == 1:
                normalized_start = occurrences[0]
                normalized_end = normalized_start + len(normalized_passage)
                mapped_span = source_mapping[normalized_start:normalized_end]
                if mapped_span and all(span is not None for span in mapped_span):
                    source_start = min(span[0] for span in mapped_span if span)
                    source_end = max(span[1] for span in mapped_span if span)
                    while source_start > 0 and raw_content[source_start - 1] in " \t":
                        source_start -= 1
                    while (
                        source_end < len(raw_content)
                        and raw_content[source_end] in " \t"
                    ):
                        source_end += 1
                    if (
                        normalize_text(raw_content[source_start:source_end])
                        == normalized_passage
                    ):
                        source_span = (source_start, source_end)

            old_location = item.get("location")
            item["normalized_passage"] = item.get("passage", "")
            if source_span is None:
                source_start, source_end = 0, len(raw_content)
                item["passage"] = raw_content
                item["reason"] = (
                    f"{item.get('reason', 'Manual review required')} "
                    "The normalized excerpt could not be mapped uniquely; the "
                    "complete original source is attached."
                )
                mapping_status = "whole_document_fallback"
            else:
                source_start, source_end = source_span
                item["passage"] = raw_content[source_start:source_end]
                mapping_status = "exact_source_span"

            item["location"] = {
                "source_start": source_start,
                "source_end": source_end,
                "line_start": len(
                    re.findall(r"\r\n|\r|\n", raw_content[:source_start])
                )
                + 1,
                "line_end": len(
                    re.findall(r"\r\n|\r|\n", raw_content[:source_end])
                )
                + 1,
                "offset_unit": "unicode_code_points_end_exclusive",
                "mapping_status": mapping_status,
                "normalized_location": old_location,
            }
            restored_items.append(item)

        return ChunkingReviewRequired(restored_items)

    def _validate_chunks(
        self,
        chunks: Sequence[Dict[str, Any]],
        document_id: str,
    ) -> None:
        if not chunks:
            raise ChunkingError(f"Document '{document_id}' produced no chunks")
        seen_chunk_ids = set()
        for index, chunk in enumerate(chunks):
            chunk_id = chunk.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ChunkingError("A chunk is missing its deterministic chunk_id")
            if chunk_id in seen_chunk_ids:
                raise ChunkingError(f"Duplicate chunk ID '{chunk_id}'")
            seen_chunk_ids.add(chunk_id)
            if chunk.get("document_id") != document_id:
                raise ChunkingError("Chunk document_id is inconsistent")
            if chunk.get("chunk_index") != index:
                raise ChunkingError("Chunk indexes are not contiguous")
            if not isinstance(chunk.get("content"), str) or not chunk["content"].strip():
                raise ChunkingError(f"Chunk {index} has missing or empty content")
            if chunk.get("source_verification_status") != "unverified":
                raise ChunkingError("Unverified source status was not preserved")
            title = chunk.get("document_title")
            if title is not None and not isinstance(title, str):
                raise ChunkingError("Chunk document_title must be a string or null")
            for field in ("source", "category", "section", "subsection"):
                if chunk.get(field) is not None and not isinstance(
                    chunk[field], str
                ):
                    raise ChunkingError(f"Chunk {field} metadata is inconsistent")
            if not isinstance(chunk.get("keywords"), list) or not all(
                isinstance(keyword, str) for keyword in chunk["keywords"]
            ):
                raise ChunkingError("Chunk keywords are inconsistent")
            for field in ("page_start", "page_end"):
                value = chunk.get(field)
                if value is not None and (
                    isinstance(value, bool) or not isinstance(value, int)
                ):
                    raise ChunkingError(f"Chunk {field} metadata is inconsistent")
            if (
                chunk.get("page_start") is not None
                and chunk.get("page_end") is not None
                and chunk["page_end"] < chunk["page_start"]
            ):
                raise ChunkingError("Chunk page range is inconsistent")
            year = chunk.get("publication_year")
            year_status = chunk.get("publication_year_verification_status")
            if year is not None and (
                isinstance(year, bool)
                or not isinstance(year, int)
                or year_status not in ("verified", "unverified")
            ):
                raise ChunkingError("Chunk publication year metadata is inconsistent")
            if chunk.get("provenance") is not None and not isinstance(
                chunk.get("provenance"), dict
            ):
                raise ChunkingError("Chunk provenance metadata is inconsistent")
            if chunk.get("encoder_max_tokens") != self.encoder_max_tokens:
                raise ChunkingError("Chunk encoder token limit is inconsistent")
            if chunk.get("tokenizer_identity") != self.tokenizer_identity:
                raise ChunkingError("Chunk tokenizer identity is inconsistent")
            if (
                chunk.get("chunking_configuration_hash")
                != self.chunking_configuration_hash
            ):
                raise ChunkingError("Chunking configuration metadata is inconsistent")
            if chunk.get("token_count") != self.count_tokens(
                compose_embedding_text(chunk)
            ):
                raise ChunkingError(f"Chunk {index} token count is inconsistent")
            if chunk["token_count"] > self.max_tokens:
                raise ChunkingError(
                    f"Chunk {index} of document '{document_id}' has "
                    f"{chunk['token_count']} embedding tokens; maximum is "
                    f"{self.max_tokens}"
                )

    @staticmethod
    def _extract_footnotes(
        raw_content: str,
        document_id: str,
    ) -> Tuple[str, Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
        source_text = unicodedata.normalize(
            "NFC",
            raw_content.replace("\r\n", "\n").replace("\r", "\n"),
        )
        body_lines: List[str] = []
        definitions: Dict[str, Dict[str, Any]] = {}
        references: Dict[str, List[Dict[str, Any]]] = {}
        review_items: List[Dict[str, Any]] = []
        active_id: Optional[str] = None
        active_lines: List[str] = []
        active_line = 0

        def finish_definition() -> None:
            nonlocal active_id, active_lines, active_line
            if active_id is None:
                return
            definition_text = normalize_text("\n".join(active_lines))
            if not definition_text or not active_lines[0].partition(":")[2].strip():
                if len(active_lines) == 1:
                    review_items.append(
                        {
                            "document_id": document_id,
                            "reason": f"Footnote '[^{active_id}]' has an empty definition.",
                            "passage": "\n".join(active_lines),
                            "location": {"line": active_line},
                        }
                    )
            if active_id in definitions:
                review_items.append(
                    {
                        "document_id": document_id,
                        "reason": f"Footnote '[^{active_id}]' has duplicate definitions.",
                        "passage": definition_text,
                        "location": {"line": active_line},
                    }
                )
            else:
                definitions[active_id] = {
                    "text": definition_text,
                    "line": active_line,
                }
            active_id = None
            active_lines = []
            active_line = 0

        for line_number, line in enumerate(source_text.split("\n"), start=1):
            definition_match = _FOOTNOTE_DEFINITION.match(line)
            if definition_match:
                finish_definition()
                active_id = definition_match.group(1).strip()
                active_lines = [normalize_text(line)]
                active_line = line_number
                body_lines.append("")
                continue

            if active_id is not None:
                if not line.strip():
                    body_lines.append("")
                    continue
                if line.startswith(("  ", "\t")):
                    active_lines.append(normalize_text(line))
                    body_lines.append("")
                    continue
                finish_definition()

            body_lines.append(line)

        finish_definition()

        for line_number, line in enumerate(body_lines, start=1):
            normalized_line = normalize_text(line)
            if not normalized_line:
                continue
            for match in _FOOTNOTE_REFERENCE.finditer(line):
                identifier = match.group(1).strip()
                references.setdefault(identifier, []).append(
                    {
                        "line": line_number,
                        "passage": normalized_line,
                    }
                )

        return (
            normalize_text("\n".join(body_lines)),
            definitions,
            references,
            review_items,
        )

    @staticmethod
    def _append_notes(existing: str, additions: Sequence[str]) -> str:
        note_parts = [part for part in (existing, *additions) if part]
        return "\n".join(note_parts)

    @classmethod
    def _attach_footnotes(
        cls,
        units: Sequence[SemanticUnit],
        definitions: Dict[str, Dict[str, Any]],
        references: Dict[str, List[Dict[str, Any]]],
        review_items: Sequence[Dict[str, Any]],
        document_id: str,
    ) -> List[SemanticUnit]:
        pending_reviews = list(review_items)
        table_reference_occurrences: Counter = Counter()
        seen_table_ids = set()

        for unit in units:
            if unit.kind != "table":
                continue
            for line in unit.text.splitlines():
                for match in _FOOTNOTE_REFERENCE.finditer(line):
                    table_reference_occurrences[
                        (match.group(1).strip(), normalize_text(line))
                    ] += 1
            if unit.structure_id not in seen_table_ids:
                for line in unit.table_reference_lines:
                    for match in _FOOTNOTE_REFERENCE.finditer(line):
                        table_reference_occurrences[
                            (match.group(1).strip(), normalize_text(line))
                        ] += 1
                seen_table_ids.add(unit.structure_id)

        for identifier, locations in references.items():
            if identifier not in definitions:
                occurrence = locations[0]
                pending_reviews.append(
                    {
                        "document_id": document_id,
                        "reason": f"Footnote reference '[^{identifier}]' has no definition.",
                        "passage": occurrence["passage"],
                        "location": {"line": occurrence["line"]},
                    }
                )

        unmatched_table_references = table_reference_occurrences.copy()
        for identifier, locations in references.items():
            for occurrence in locations:
                passage_key = (identifier, occurrence["passage"])
                if unmatched_table_references[passage_key] > 0:
                    unmatched_table_references[passage_key] -= 1
                    continue
                pending_reviews.append(
                    {
                        "document_id": document_id,
                        "reason": f"Footnote reference '[^{identifier}]' is not uniquely "
                        "associated with a recognized table row.",
                        "passage": occurrence["passage"],
                        "location": {"line": occurrence["line"]},
                    }
                )

        for identifier, definition in definitions.items():
            if identifier not in references:
                pending_reviews.append(
                    {
                        "document_id": document_id,
                        "reason": f"Footnote '[^{identifier}]' has no reference.",
                        "passage": definition["text"],
                        "location": {"line": definition["line"]},
                    }
                )

        if pending_reviews:
            raise ChunkingReviewRequired(pending_reviews)

        attached_units = []
        for unit in units:
            if unit.kind != "table":
                attached_units.append(unit)
                continue

            context_ids = list(dict.fromkeys(unit.table_context_refs))
            row_ids = [
                identifier
                for identifier in dict.fromkeys(unit.footnote_refs)
                if identifier not in context_ids
            ]
            context_notes = [
                definitions[identifier]["text"] for identifier in context_ids
            ]
            row_note_pairs = [
                (identifier, definitions[identifier]["text"])
                for identifier in row_ids
            ]
            row_notes = [note for _, note in row_note_pairs]
            attached_units.append(
                replace(
                    unit,
                    notes=cls._append_notes(unit.notes, row_notes),
                    table_notes=cls._append_notes(unit.table_notes, context_notes),
                    footnote_notes=row_note_pairs,
                )
            )
        return attached_units

    def _group_units(
        self,
        units: Sequence[SemanticUnit],
        document: Dict[str, Any],
    ) -> List[List[SemanticUnit]]:
        groups: List[List[SemanticUnit]] = []
        current: List[SemanticUnit] = []

        for unit in units:
            candidate = current + [unit]
            token_count = self._group_token_count(candidate, document)
            if token_count <= self.target_tokens:
                current = candidate
                continue

            if current:
                groups.append(current)
                overlap = self._overlap_suffix(current, unit, document)
                current = overlap + [unit]
            else:
                current = [unit]

            token_count = self._group_token_count(current, document)
            if token_count > self.max_tokens:
                raise ChunkingReviewRequired(
                    [
                        {
                            "document_id": document["document_id"],
                            "reason": "An indivisible semantic unit exceeds the "
                            f"verified encoder token limit ({token_count} > "
                            f"{self.max_tokens}); it was not split or truncated.",
                            "passage": self._join_units(current),
                            "location": {
                                "paragraph_index": current[-1].paragraph_index,
                            },
                        }
                    ]
                )

        if current:
            groups.append(current)
        return groups

    def _overlap_suffix(
        self,
        previous: Sequence[SemanticUnit],
        next_unit: SemanticUnit,
        document: Dict[str, Any],
    ) -> List[SemanticUnit]:
        if (
            not self.overlap_tokens
            or previous[-1].paragraph_index != next_unit.paragraph_index
            or previous[-1].kind != "sentence"
        ):
            return []

        suffix: List[SemanticUnit] = []
        for unit in reversed(previous):
            if unit.paragraph_index != next_unit.paragraph_index:
                break
            if unit.kind != "sentence":
                break
            candidate = [unit] + suffix
            overlap_content = self._join_units(candidate)
            if self.count_tokens(overlap_content) > self.overlap_tokens:
                break
            if self._group_token_count(candidate + [next_unit], document) > self.max_tokens:
                break
            suffix = candidate
        return suffix

    def _group_token_count(
        self,
        units: Sequence[SemanticUnit],
        document: Dict[str, Any],
    ) -> int:
        embedding_text = compose_embedding_text(
            {
                "document_title": document["document_title"],
                "content": self._join_units(units),
                "keywords": document["keywords"],
            }
        )
        return self.count_tokens(embedding_text)

    @staticmethod
    def _join_units(units: Sequence[SemanticUnit]) -> str:
        content = ""
        previous: Optional[SemanticUnit] = None
        pending_table_notes = ""
        active_heading_lines: List[str] = []
        emitted_footnote_ids = set()
        for unit in units:
            same_structure = (
                previous is not None
                and previous.kind == unit.kind
                and previous.structure_id is not None
                and previous.structure_id == unit.structure_id
            )
            if pending_table_notes and not same_structure:
                content += "\n" + pending_table_notes
                pending_table_notes = ""

            heading_added = False
            heading_lines = unit.heading_context.splitlines()
            if heading_lines != active_heading_lines:
                common_prefix = 0
                while (
                    common_prefix < len(active_heading_lines)
                    and common_prefix < len(heading_lines)
                    and active_heading_lines[common_prefix]
                    == heading_lines[common_prefix]
                ):
                    common_prefix += 1
                added_headings = heading_lines[common_prefix:]
                if added_headings:
                    if content:
                        content += "\n"
                    content += "\n".join(added_headings)
                    heading_added = True
                active_heading_lines = heading_lines

            if unit.kind in ("list", "table"):
                if content:
                    content += (
                        "\n"
                        if same_structure or heading_added
                        else unit.separator_before
                    )
                if not same_structure and unit.context:
                    content += unit.context + "\n"
                content += unit.text
            else:
                if content:
                    separator = "\n" if heading_added else unit.separator_before
                    content += separator + unit.text
                else:
                    content = unit.text
            if unit.kind == "table":
                if unit.footnote_notes:
                    row_notes = []
                    for identifier, note in unit.footnote_notes:
                        if identifier not in emitted_footnote_ids:
                            row_notes.append(note)
                            emitted_footnote_ids.add(identifier)
                    if row_notes:
                        content += "\n" + "\n".join(row_notes)
                elif unit.notes:
                    content += "\n" + unit.notes
                pending_table_notes = unit.table_notes
            previous = unit

        if pending_table_notes:
            content += "\n" + pending_table_notes
        return content

    @classmethod
    def _semantic_units(
        cls,
        paragraph: str,
        paragraph_index: int = 0,
        first_separator: str = "",
        document_id: str = "",
        structure_prefix: Optional[str] = None,
    ) -> List[SemanticUnit]:
        structured_units = cls._table_units(
            paragraph,
            paragraph_index,
            first_separator,
            document_id,
            structure_prefix,
        )
        if structured_units is None:
            structured_units = cls._list_units(
                paragraph,
                paragraph_index,
                first_separator,
            )
        if structured_units is not None:
            return structured_units

        sentences = cls._split_sentences(paragraph)
        return [
            SemanticUnit(
                paragraph_index,
                sentence,
                first_separator if index == 0 else " ",
                "sentence",
            )
            for index, sentence in enumerate(sentences)
        ]

    @classmethod
    def _table_units(
        cls,
        paragraph: str,
        paragraph_index: int,
        first_separator: str,
        document_id: str,
        structure_prefix: Optional[str] = None,
    ) -> Optional[List[SemanticUnit]]:
        lines = paragraph.split("\n")
        table_prefix = structure_prefix or str(paragraph_index)
        pipe_indexes = [index for index, line in enumerate(lines) if "|" in line]
        tab_indexes = [index for index, line in enumerate(lines) if "\t" in line]

        if pipe_indexes:
            if any(r"\|" in lines[index] for index in pipe_indexes):
                raise ChunkingReviewRequired(
                    [
                        {
                            "document_id": document_id,
                            "reason": "Escaped pipe characters make the Markdown "
                            "table structure ambiguous.",
                            "passage": paragraph,
                            "location": {"paragraph_index": paragraph_index},
                        }
                    ]
                )
            header_indexes = [
                index
                for index in pipe_indexes
                if index + 1 < len(lines)
                and cls._is_table_separator(lines[index + 1])
            ]
            if not header_indexes:
                if len(pipe_indexes) > 1 or any(
                    lines[index].count("|") > 1 for index in pipe_indexes
                ):
                    raise ChunkingReviewRequired(
                        [
                            {
                                "document_id": document_id,
                                "reason": "Table structure is ambiguous: a "
                                "Markdown-like structure has no unambiguous header "
                                "and separator row.",
                                "passage": paragraph,
                                "location": {"paragraph_index": paragraph_index},
                            }
                        ]
                    )
                return None

            units: List[SemanticUnit] = []
            for table_index, header_index in enumerate(header_indexes):
                header_cells = cls._table_cells(lines[header_index])
                separator_cells = cls._table_cells(lines[header_index + 1])
                if len(header_cells) < 2 or len(header_cells) != len(separator_cells):
                    raise ChunkingReviewRequired(
                        [
                            {
                                "document_id": document_id,
                                "reason": "Markdown table header and separator "
                                "columns do not match.",
                                "passage": paragraph,
                                "location": {"paragraph_index": paragraph_index},
                            }
                        ]
                    )
                if not all(
                    cls._is_table_separator_cell(cell)
                    for cell in separator_cells
                ):
                    raise ChunkingReviewRequired(
                        [
                            {
                                "document_id": document_id,
                                "reason": "Markdown table separator is malformed.",
                                "passage": paragraph,
                                "location": {"paragraph_index": paragraph_index},
                            }
                        ]
                    )
                end_index = (
                    header_indexes[table_index + 1]
                    if table_index + 1 < len(header_indexes)
                    else len(lines)
                )
                prefix_lines = (
                    lines[:header_index] if table_index == 0 else []
                )
                units.extend(
                    cls._table_row_units(
                        lines,
                        header_index,
                        header_index + 2,
                        end_index,
                        paragraph_index,
                        first_separator if table_index == 0 else "\n",
                        "|",
                        f"table:{table_prefix}:{table_index}",
                        prefix_lines,
                        document_id,
                        multiple_tables=len(header_indexes) > 1,
                        paragraph=paragraph,
                    )
                )
            return units

        if tab_indexes:
            if len(tab_indexes) < 2:
                tab_line = lines[tab_indexes[0]]
                if not re.search(r"[.!?]\s*$", tab_line):
                    raise ChunkingReviewRequired(
                        [
                            {
                                "document_id": document_id,
                                "reason": "A tab-delimited row has no unambiguous "
                                "header and data row.",
                                "passage": paragraph,
                                "location": {"paragraph_index": paragraph_index},
                            }
                        ]
                    )
                return None
            header_index = tab_indexes[0]
            first_row = lines[header_index].split("\t")
            if len(first_row) < 2:
                raise ChunkingReviewRequired(
                    [
                        {
                            "document_id": document_id,
                            "reason": "Tabular structure has an invalid header.",
                            "passage": paragraph,
                            "location": {"paragraph_index": paragraph_index},
                        }
                    ]
                )
            repeated_headers = [
                index
                for index in tab_indexes[1:]
                if normalize_text(lines[index]) == normalize_text(lines[header_index])
            ]
            if repeated_headers:
                raise ChunkingReviewRequired(
                    [
                        {
                            "document_id": document_id,
                            "reason": "A repeated tabular header may mark a second "
                            "table or a page continuation; its boundary requires "
                            "manual review.",
                            "passage": paragraph,
                            "location": {
                                "paragraph_index": paragraph_index,
                                "line_index": repeated_headers[0],
                            },
                        }
                    ]
                )
            return cls._table_row_units(
                lines,
                header_index,
                tab_indexes[1],
                len(lines),
                paragraph_index,
                first_separator,
                "\t",
                f"table:{table_prefix}:0",
                [],
                document_id,
                paragraph=paragraph,
            )

        return None

    @classmethod
    def _table_row_units(
        cls,
        lines: Sequence[str],
        header_index: int,
        first_data_index: int,
        end_index: int,
        paragraph_index: int,
        first_separator: str,
        delimiter: str,
        structure_id: str,
        prefix_lines: Sequence[str],
        document_id: str,
        *,
        multiple_tables: bool = False,
        paragraph: str,
    ) -> List[SemanticUnit]:
        header = lines[header_index]
        separator = (
            lines[header_index + 1]
            if delimiter == "|"
            else None
        )
        header_columns = (
            len(cls._table_cells(header))
            if delimiter == "|"
            else len(header.split("\t"))
        )
        rows: List[str] = []
        leading_notes: List[str] = []
        trailing_notes: List[str] = []
        has_data_row = False

        for line_index in range(first_data_index, end_index):
            line = lines[line_index]
            if delimiter in line:
                try:
                    cells = (
                        cls._table_cells(line)
                        if delimiter == "|"
                        else line.split("\t")
                    )
                except ChunkingError as exc:
                    raise ChunkingReviewRequired(
                        [
                            {
                                "document_id": document_id,
                                "reason": str(exc),
                                "passage": paragraph,
                                "location": {"paragraph_index": paragraph_index},
                            }
                        ]
                    ) from exc
                if len(cells) != header_columns:
                    raise ChunkingReviewRequired(
                        [
                            {
                                "document_id": document_id,
                                "reason": "Table row column count does not match its "
                                "header.",
                                "passage": paragraph,
                                "location": {"paragraph_index": paragraph_index},
                            }
                        ]
                    )
                rows.append(line)
                has_data_row = True
            elif line.strip():
                if any(
                    delimiter in later_line
                    for later_line in lines[line_index + 1 : end_index]
                ):
                    raise ChunkingReviewRequired(
                        [
                            {
                                "document_id": document_id,
                                "reason": "Text between tabular rows may be a title "
                                "separating tables; the boundary is ambiguous.",
                                "passage": paragraph,
                                "location": {
                                    "paragraph_index": paragraph_index,
                                    "line_index": line_index,
                                },
                            }
                        ]
                    )
                if has_data_row:
                    trailing_notes.append(line)
                else:
                    leading_notes.append(line)

        if multiple_tables and trailing_notes:
            raise ChunkingReviewRequired(
                [
                    {
                        "document_id": document_id,
                        "reason": "Text between Markdown tables cannot be assigned "
                        "reliably to either table.",
                        "passage": "\n".join(trailing_notes),
                        "location": {"paragraph_index": paragraph_index},
                    }
                ]
            )

        if not rows:
            rows = []
        context = [line for line in prefix_lines if line.strip()] + [header]
        if separator is not None:
            context.append(separator)
        context.extend(leading_notes)
        context_text = "\n".join(context)
        reference_lines = [header]
        if separator is not None:
            reference_lines.append(separator)
        reference_lines.extend(leading_notes)
        reference_lines.extend(trailing_notes)
        reference_text = "\n".join(reference_lines)
        context_refs = tuple(
            match.group(1).strip()
            for match in _FOOTNOTE_REFERENCE.finditer(reference_text)
        )
        units = []
        for row in rows or [""]:
            row_refs = tuple(
                match.group(1).strip()
                for match in _FOOTNOTE_REFERENCE.finditer(row)
            )
            units.append(
                SemanticUnit(
                    paragraph_index,
                    row,
                    first_separator if not units else "\n",
                    "table",
                    structure_id=structure_id,
                    context=context_text,
                    table_notes="\n".join(trailing_notes),
                    footnote_refs=row_refs,
                    table_context_refs=context_refs,
                    table_reference_lines=tuple(reference_lines),
                )
            )
        return units

    @staticmethod
    def _table_cells(line: str) -> List[str]:
        stripped = line.strip()
        if r"\|" in stripped:
            raise ChunkingError(
                "Table structure is ambiguous: escaped pipe characters are unsupported"
            )
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|"):
            stripped = stripped[:-1]
        return [cell.strip() for cell in stripped.split("|")]

    @staticmethod
    def _is_table_separator(line: str) -> bool:
        cells = MedicalDocumentChunker._table_cells(line)
        return len(cells) >= 2 and all(
            MedicalDocumentChunker._is_table_separator_cell(cell)
            for cell in cells
        )

    @staticmethod
    def _is_table_separator_cell(cell: str) -> bool:
        return bool(_TABLE_SEPARATOR_CELL.fullmatch(cell.strip()))

    @classmethod
    def _list_units(
        cls,
        paragraph: str,
        paragraph_index: int,
        first_separator: str,
    ) -> Optional[List[SemanticUnit]]:
        lines = paragraph.split("\n")
        item_indexes = [
            index for index, line in enumerate(lines) if _LIST_ITEM.match(line)
        ]
        if not item_indexes:
            return None

        prefix = [line for line in lines[: item_indexes[0]] if line.strip()]
        items: List[List[str]] = []
        for line in lines[item_indexes[0] :]:
            if _LIST_ITEM.match(line):
                items.append([line])
            elif items:
                items[-1].append(line)

        units = []
        for item in items:
            units.append(
                SemanticUnit(
                    paragraph_index,
                    "\n".join(item),
                    first_separator if not units else "\n",
                    "list",
                    structure_id=f"list:{paragraph_index}",
                    context="\n".join(prefix),
                )
            )
        return units

    @staticmethod
    def _split_sentences(paragraph: str) -> List[str]:
        sentences = [
            sentence.strip()
            for sentence in _SENTENCE_BOUNDARY.split(paragraph)
            if sentence.strip()
        ]
        return sentences or [paragraph.strip()]

    @classmethod
    def _group_related_units(
        cls,
        units: Sequence[SemanticUnit],
        document_id: str,
    ) -> List[SemanticUnit]:
        review_items: List[Dict[str, Any]] = []
        for index, current in enumerate(units[:-1]):
            following = units[index + 1]
            if (
                current.kind == "sentence"
                and following.kind == "sentence"
                and _CONTEXTUAL_INTRODUCTION.match(current.text)
                and cls._is_recommendation_statement(following.text)
            ):
                review_items.append(
                    {
                        "document_id": document_id,
                        "reason": "A contextual introduction precedes a separate "
                        "recommendation; their clinical relationship is not explicit.",
                        "passage": cls._join_units((current, following)),
                        "location": {
                            "paragraph_index": current.paragraph_index,
                            "unit_start": index,
                            "unit_end": index + 1,
                        },
                    }
                )

        index = 0
        while index < len(units):
            current = units[index]
            if current.kind != "sentence" or not cls._is_condition_clause(current.text):
                index += 1
                continue

            first_condition = index
            last_condition = index
            while (
                last_condition + 1 < len(units)
                and units[last_condition + 1].kind == "sentence"
                and units[last_condition + 1].paragraph_index
                == current.paragraph_index
                and cls._is_condition_clause(units[last_condition + 1].text)
            ):
                last_condition += 1

            passage_start = first_condition
            passage_end = last_condition + 1
            if (
                passage_start > 0
                and units[passage_start - 1].kind == "sentence"
            ):
                passage_start -= 1
            if (
                passage_end < len(units)
                and units[passage_end].kind == "sentence"
            ):
                passage_end += 1
            review_items.append(
                {
                    "document_id": document_id,
                    "reason": "A standalone condition has no explicit syntactic "
                    "link to the preceding or following statement.",
                    "passage": cls._join_units(units[passage_start:passage_end]),
                    "location": {
                        "paragraph_index": current.paragraph_index,
                        "unit_start": first_condition,
                        "unit_end": last_condition,
                    },
                }
            )
            index = last_condition + 1

        if review_items:
            raise ChunkingReviewRequired(review_items)

        grouped: List[SemanticUnit] = []
        index = 0
        while index < len(units):
            current = units[index]

            if (
                current.kind == "sentence"
                and cls._starts_exception(current.text)
            ):
                if not grouped or not cls._is_recommendation_statement(
                    grouped[-1].text
                ):
                    raise ChunkingReviewRequired(
                        [
                            {
                                "document_id": document_id,
                                "reason": "An exception clause has no unique "
                                "preceding recommendation in the local passage.",
                                "passage": cls._join_units(
                                    ([grouped[-1]] if grouped else []) + [current]
                                ),
                                "location": {
                                    "paragraph_index": current.paragraph_index,
                                    "unit_index": index,
                                },
                            }
                        ]
                    )
                grouped[-1] = cls._merge_units(grouped[-1], current, "semantic")
                index += 1
                continue

            if grouped and cls._is_limiter_statement(current.text):
                context_start = len(grouped) - 1
                while (
                    context_start > 0
                    and grouped[context_start - 1].kind in ("sentence", "semantic")
                    and grouped[context_start - 1].paragraph_index
                    == current.paragraph_index
                ):
                    context_start -= 1
                antecedent_units = grouped[context_start:]
                antecedent_text = " ".join(unit.text for unit in antecedent_units)

                if cls._is_related_limiter(antecedent_text, current.text):
                    if not cls._has_unambiguous_limiter_antecedent(
                        antecedent_text,
                        current.text,
                    ):
                        raise ChunkingReviewRequired(
                            [
                                {
                                    "document_id": document_id,
                                    "reason": "A negation or limitation may refer to "
                                    "more than one preceding clinical subject.",
                                    "passage": cls._join_units(
                                        antecedent_units + [current]
                                    ),
                                    "location": {
                                        "paragraph_index": current.paragraph_index,
                                        "unit_index": index,
                                    },
                                }
                            ]
                        )
                    merged = antecedent_units[0]
                    for antecedent in antecedent_units[1:]:
                        merged = cls._merge_units(merged, antecedent, "semantic")
                    merged = cls._merge_units(merged, current, "semantic")
                    grouped[context_start:] = [merged]
                    index += 1
                    continue
                if _ANAPHORIC_START.match(current.text):
                    raise ChunkingReviewRequired(
                        [
                            {
                                "document_id": document_id,
                                "reason": "An anaphoric negation has no unique "
                                "preceding antecedent.",
                                "passage": cls._join_units(
                                    antecedent_units + [current]
                                ),
                                "location": {
                                    "paragraph_index": current.paragraph_index,
                                    "unit_index": index,
                                },
                            }
                        ]
                    )

            grouped.append(current)
            index += 1

        return grouped

    @classmethod
    def _is_condition_clause(cls, sentence: str) -> bool:
        return bool(_CONDITION_LEAD.match(sentence)) and not cls._is_recommendation_statement(
            sentence
        )

    @staticmethod
    def _is_recommendation_statement(sentence: str) -> bool:
        return bool(_RECOMMENDATION_LANGUAGE.search(sentence))

    @classmethod
    def _starts_exception(cls, sentence: str) -> bool:
        return bool(_EXCEPTION_LEAD.match(sentence))

    @staticmethod
    def _is_related_limiter(previous: str, current: str) -> bool:
        return bool(
            _ANTECEDENT_LANGUAGE.search(previous)
            and _LIMITING_LANGUAGE.search(current)
            and (
                _ANAPHORIC_START.match(current)
                or _DIRECT_LIMITER_START.match(current)
            )
        )

    @staticmethod
    def _is_limiter_statement(current: str) -> bool:
        return bool(
            _LIMITING_LANGUAGE.search(current)
            and (
                _ANAPHORIC_START.match(current)
                or _DIRECT_LIMITER_START.match(current)
            )
        )

    @staticmethod
    def _has_unambiguous_limiter_antecedent(
        previous: str,
        current: str,
    ) -> bool:
        masculine_subjects = {
            "traitement",
            "médicament",
            "patient",
            "diagnostic",
            "dispositif",
        }
        feminine_subjects = {
            "recommandation",
            "administration",
            "thérapie",
        }
        matches = [
            match.group(1).lower()
            for match in re.finditer(
                r"\b(traitement|médicament|patients?|diagnostic|dispositif|"
                r"recommandation|administration|thérap\w*)\b",
                previous,
                re.IGNORECASE,
            )
        ]
        if not matches:
            return False

        current_lower = current.lower()
        if re.match(r"^(?:cette\s+recommandation|la\s+recommandation|elle|elles|celle)", current_lower):
            compatible = [
                subject
                for subject in matches
                if subject in feminine_subjects or subject.startswith("thérap")
            ]
        elif re.match(r"^(?:ces\s+patients?|ces\s+derniers)", current_lower):
            compatible = [subject for subject in matches if subject.startswith("patient")]
        elif re.match(r"^(?:il|ils|ce\s+traitement|le\s+traitement|celui)", current_lower):
            compatible = [
                subject
                for subject in matches
                if subject in masculine_subjects
            ]
        else:
            compatible = matches
        return len(compatible) == 1

    @staticmethod
    def _merge_units(
        first: SemanticUnit,
        second: SemanticUnit,
        kind: str,
    ) -> SemanticUnit:
        return SemanticUnit(
            first.paragraph_index,
            first.text + second.separator_before + second.text,
            first.separator_before,
            kind,
            heading_context=first.heading_context,
        )

    def _chunk_id(
        self,
        document_id: str,
        document_hash: str,
        chunk_index: int,
        chunk_hash: str,
    ) -> str:
        identity = "\0".join(
            (
                self.chunking_configuration_hash,
                document_id,
                document_hash,
                str(chunk_index),
                chunk_hash,
            )
        )
        return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))

    @staticmethod
    def _publication_year(
        document: Dict[str, Any],
        title: Any,
        source: Any,
    ) -> Tuple[Optional[int], Optional[str]]:
        publication_year = document.get("publication_year")
        publication_year_status = document.get(
            "publication_year_verification_status"
        )
        if publication_year is not None:
            if (
                isinstance(publication_year, bool)
                or not isinstance(publication_year, int)
            ):
                raise ChunkingError("publication_year must be an integer")
            if publication_year_status not in ("verified", "unverified"):
                raise ChunkingError(
                    "publication_year requires an explicit "
                    "publication_year_verification_status"
                )
            return publication_year, publication_year_status

        declared_years = {
            int(match)
            for value in (title, source)
            if isinstance(value, str)
            for match in re.findall(r"\b(?:19|20)\d{2}\b", value)
        }
        if len(declared_years) == 1:
            return declared_years.pop(), "unverified"
        return None, None

    @classmethod
    def _normalize_json_value(cls, value: Any) -> Any:
        if isinstance(value, str):
            return normalize_text(value)
        if isinstance(value, list):
            return [cls._normalize_json_value(item) for item in value]
        if isinstance(value, dict):
            return {
                normalize_text(str(key)): cls._normalize_json_value(item)
                for key, item in value.items()
            }
        return value

    @staticmethod
    def _hash_text(text: str) -> str:
        try:
            serialized = normalize_text(text).encode("utf-8")
        except UnicodeError as exc:
            raise ChunkingError("Chunk content cannot be encoded as UTF-8") from exc
        return hashlib.sha256(serialized).hexdigest()

    @staticmethod
    def _hash_json(value: Dict[str, Any]) -> str:
        try:
            serialized = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError, UnicodeError) as exc:
            raise ChunkingError(
                "Chunking metadata is not JSON serializable"
            ) from exc
        return hashlib.sha256(serialized).hexdigest()
