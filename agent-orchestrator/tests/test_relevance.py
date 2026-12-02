import pytest
from pydantic import ValidationError

from app.config import Settings
from app.rag.relevance import evaluate_relevance


@pytest.fixture
def synthetic_documents():
    """Synthetic unit-test scores; these are not measurements from Qdrant."""
    return [
        {
            "id": "synthetic-1",
            "title": "First test document",
            "source": "Synthetic fixture",
            "content": "First synthetic content",
            "score": 0.82,
        },
        {
            "id": "synthetic-2",
            "title": "Second test document",
            "source": "Synthetic fixture",
            "content": "Second synthetic content",
            "score": 0.71,
        },
        {
            "id": "synthetic-3",
            "title": "Third test document",
            "source": "Synthetic fixture",
            "content": "Third synthetic content",
            "score": 0.43,
        },
    ]


def test_empty_results_have_no_documents_status():
    decision = evaluate_relevance([], minimum_score=None)

    assert decision == {
        "accepted_documents": [],
        "status": "no_documents",
        "reason": "no_documents_returned",
        "retrieved_count": 0,
        "accepted_count": 0,
        "raw_scores": [],
    }


def test_one_document_can_be_accepted(synthetic_documents):
    decision = evaluate_relevance([synthetic_documents[0]], minimum_score=0.7)

    assert decision["status"] == "available"
    assert decision["accepted_documents"] == [synthetic_documents[0]]
    assert decision["accepted_documents"][0]["source"] == "Synthetic fixture"
    assert decision["accepted_documents"][0]["score"] == 0.82
    assert decision["raw_scores"] == [0.82]


def test_multiple_accepted_documents_keep_input_order_and_scores(
    synthetic_documents,
):
    decision = evaluate_relevance(synthetic_documents, minimum_score=0.7)

    assert decision["status"] == "available"
    assert [doc["id"] for doc in decision["accepted_documents"]] == [
        "synthetic-1",
        "synthetic-2",
    ]
    assert [doc["score"] for doc in decision["accepted_documents"]] == [0.82, 0.71]
    assert decision["raw_scores"] == [0.82, 0.71, 0.43]
    assert decision["retrieved_count"] == 3
    assert decision["accepted_count"] == 2


def test_all_documents_below_configured_threshold_are_rejected(
    synthetic_documents,
):
    decision = evaluate_relevance(synthetic_documents, minimum_score=0.9)

    assert decision["status"] == "insufficient_relevance"
    assert decision["reason"] == "no_documents_met_relevance_threshold"
    assert decision["accepted_documents"] == []
    assert decision["retrieved_count"] == 3
    assert decision["accepted_count"] == 0
    assert decision["raw_scores"] == [0.82, 0.71, 0.43]


def test_unset_threshold_fails_closed_for_nonempty_results(synthetic_documents):
    decision = evaluate_relevance(synthetic_documents, minimum_score=None)

    assert decision["status"] == "insufficient_relevance"
    assert decision["reason"] == "relevance_threshold_not_configured"
    assert decision["accepted_documents"] == []
    assert decision["retrieved_count"] == 3
    assert decision["accepted_count"] == 0
    assert decision["raw_scores"] == [0.82, 0.71, 0.43]


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -float("inf"), -1.01, 1.01, "not-a-score"],
)
def test_settings_reject_invalid_relevance_thresholds(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rag_min_relevance_score=value)


def test_missing_environment_threshold_is_unset_and_fails_closed(
    monkeypatch,
    synthetic_documents,
):
    monkeypatch.delenv("RAG_MIN_RELEVANCE_SCORE", raising=False)
    configuration = Settings(_env_file=None)

    assert configuration.rag_min_relevance_score is None
    decision = evaluate_relevance(
        synthetic_documents,
        minimum_score=configuration.rag_min_relevance_score,
    )
    assert decision["status"] == "insufficient_relevance"
    assert decision["reason"] == "relevance_threshold_not_configured"


def test_non_finite_document_score_is_rejected(synthetic_documents):
    malformed_documents = [{**synthetic_documents[0], "score": float("nan")}]

    with pytest.raises(ValueError, match="finite score"):
        evaluate_relevance(malformed_documents, minimum_score=0.5)
