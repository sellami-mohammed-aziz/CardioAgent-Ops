import math
from typing import Any, Dict, List, Literal, Optional, Sequence, TypedDict


RelevanceStatus = Literal["available", "no_documents", "insufficient_relevance"]


class RelevanceDecision(TypedDict):
    accepted_documents: List[Dict[str, Any]]
    status: RelevanceStatus
    reason: str
    retrieved_count: int
    accepted_count: int
    raw_scores: List[float]


def validate_relevance_threshold(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("RAG relevance threshold must be a finite COSINE score")

    threshold = float(value)
    if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
        raise ValueError("RAG relevance threshold must be between -1 and 1")
    return threshold


def evaluate_relevance(
    documents: Sequence[Dict[str, Any]],
    minimum_score: Optional[float],
) -> RelevanceDecision:
    """Apply a fail-closed COSINE policy; an unset threshold accepts no documents."""
    threshold = validate_relevance_threshold(minimum_score)
    if len(documents) == 0:
        return {
            "accepted_documents": [],
            "status": "no_documents",
            "reason": "no_documents_returned",
            "retrieved_count": 0,
            "accepted_count": 0,
            "raw_scores": [],
        }

    scores = []
    for index, document in enumerate(documents):
        if not isinstance(document, dict):
            raise ValueError(f"Retrieved document at index {index} must be an object")
        score = document.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(
                f"Retrieved document at index {index} must have a numeric score"
            )
        score = float(score)
        if not math.isfinite(score):
            raise ValueError(
                f"Retrieved document at index {index} must have a finite score"
            )
        scores.append(score)

    if threshold is None:
        return {
            "accepted_documents": [],
            "status": "insufficient_relevance",
            "reason": "relevance_threshold_not_configured",
            "retrieved_count": len(documents),
            "accepted_count": 0,
            "raw_scores": scores,
        }

    accepted_documents = [
        document
        for document, score in zip(documents, scores)
        if score >= threshold
    ]
    if not accepted_documents:
        return {
            "accepted_documents": [],
            "status": "insufficient_relevance",
            "reason": "no_documents_met_relevance_threshold",
            "retrieved_count": len(documents),
            "accepted_count": 0,
            "raw_scores": scores,
        }

    return {
        "accepted_documents": accepted_documents,
        "status": "available",
        "reason": "documents_met_relevance_threshold",
        "retrieved_count": len(documents),
        "accepted_count": len(accepted_documents),
        "raw_scores": scores,
    }
