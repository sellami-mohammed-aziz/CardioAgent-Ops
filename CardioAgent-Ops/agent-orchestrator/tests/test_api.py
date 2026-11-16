from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "agent-orchestrator"
    assert "mock_mode" in data


def test_orchestrate_endpoint_simple():
    payload = {
        "question": "Analyse du premier et second bruit cardiaque B1 B2"
    }
    response = client.post("/orchestrate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["success", "rejected"]
    assert data["question"] == payload["question"]
    assert data["analyst_output"] is not None
    assert data["cardiologist_output"] is not None
    assert data["audit_output"] is not None


def test_orchestrate_endpoint_with_audio_context():
    payload = {
        "question": "Diagnostic suspect pour souffle systolique enregistre",
        "audio_context": {
            "predicted_class": "Murmur",
            "probabilities": {"Normal": 0.05, "Murmur": 0.95},
            "signal_length_seconds": 5.0,
            "best_model": "ResNet18"
        },
        "patient_age": 62
    }
    response = client.post("/orchestrate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["success", "rejected"]
    assert data["audio_context"]["predicted_class"] == "Murmur"
    assert data["cardiologist_output"]["confidence_score"] > 0.0


def test_orchestrate_endpoint_invalid_payload():
    payload = {
        "question": "a"  # Too short (min_length=3)
    }
    response = client.post("/orchestrate", json=payload)
    assert response.status_code == 422
