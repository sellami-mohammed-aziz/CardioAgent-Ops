import pytest

from app.config import settings


@pytest.fixture(autouse=True)
def use_mock_services(monkeypatch):
    monkeypatch.setattr(settings, "mock_mode", True)


@pytest.fixture
def audio_engine_result():
    return {
        "schema_version": "1.0.0",
        "label": 1,
        "predicted_class": "abnormal",
        "score": {
            "value": 0.75,
            "kind": "mean_member_reference_percentiles",
            "threshold": 0.6115426105717369,
            "operating_point": "youden",
            "threshold_basis": "observed_current_behavior_not_clinically_calibrated",
        },
        "fallback_used": False,
        "n_cycles": 2,
        "member_scores": {
            "xgb_cycles_all": 0.4,
            "svm_agg": 0.5,
            "resnet18": 0.6,
        },
        "member_percentiles": {
            "xgb_cycles_all": 0.7,
            "svm_agg": 0.8,
            "resnet18": 0.75,
        },
        "mfcc26_fallback_score": 0.55,
        "signal_duration_seconds": None,
        "request_id": "test-request",
        "extensions": {},
    }
