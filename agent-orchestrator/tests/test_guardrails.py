import pytest
from pydantic import ValidationError
from app.schemas.models import (
    UserRequest,
    AudioFeatureContext,
    AnalystOutput,
    CardiologistOutput,
    AuditOutput,
    OrchestrationResponse
)


def test_user_request_valid():
    req = UserRequest(
        question="Est-ce que ce souffle systolique est pathologique ?",
        patient_age=45
    )
    assert req.question == "Est-ce que ce souffle systolique est pathologique ?"
    assert req.patient_age == 45


def test_user_request_invalid_length():
    with pytest.raises(ValidationError):
        UserRequest(question="a")


def test_audio_feature_context_defaults():
    ctx = AudioFeatureContext(
        predicted_class="Murmur",
        probabilities={"Normal": 0.1, "Murmur": 0.9}
    )
    assert ctx.predicted_class == "Murmur"
    assert ctx.probabilities["Murmur"] == 0.9
    assert ctx.best_model == "ResNet18"


def test_cardiologist_output_validation():
    cardio = CardiologistOutput(
        auscultation_summary="Souffle holosystolique apexien",
        esc_guideline_references=["ESC 2021 Valvular Guidelines"],
        differential_diagnosis=["Insuffisance Mitrale"],
        confidence_score=0.9,
        recommended_next_steps=["Échocardiographie ETT"]
    )
    assert cardio.confidence_score == 0.9
    assert "Assistance décisionnelle" in cardio.disclaimer


def test_cardiologist_output_invalid_confidence():
    with pytest.raises(ValidationError):
        CardiologistOutput(
            auscultation_summary="Résumé",
            confidence_score=1.5
        )


def test_audit_output_validation():
    audit = AuditOutput(
        approved=True,
        rag_grounded=True,
        safety_compliant=True,
        critique_notes="Conforme et sécurisé",
        score=0.95
    )
    assert audit.approved is True
    assert audit.score == 0.95
