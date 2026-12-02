from fastapi.testclient import TestClient
import httpx
import pytest

from app import main as main_module
from app.main import app
from app.clients.audio_engine_client import (
    AudioEngineContractError,
    AudioEngineHTTPError,
    AudioEngineInvalidJSONError,
    AudioEngineRequestError,
    AudioEngineTimeoutError,
)
from app.schemas.audio_contract import AudioEngineResult
from app.schemas.models import CardiologistOutput

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "agent-orchestrator"
    assert "mock_mode" in data


def test_orchestrate_endpoint_simple(monkeypatch):
    # Synthetic mock scores; this cutoff is test-only and not a calibrated default.
    monkeypatch.setattr(main_module.settings, "rag_min_relevance_score", 0.5)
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
    assert data["rag_decision"]["status"] == "available"
    assert data["rag_decision"]["retrieved_count"] > 0
    assert data["rag_decision"]["accepted_count"] > 0
    assert data["retrieved_documents"][0]["title"]


def test_orchestrate_endpoint_with_audio_context(audio_engine_result, monkeypatch):
    # Synthetic mock scores; this cutoff is test-only and not a calibrated default.
    monkeypatch.setattr(main_module.settings, "rag_min_relevance_score", 0.5)
    payload = {
        "question": "Diagnostic suspect pour souffle systolique enregistre",
        "audio_context": {
            **audio_engine_result
        },
        "patient_age": 62
    }
    response = client.post("/orchestrate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["success", "rejected"]
    assert data["audio_context"]["predicted_class"] == "abnormal"
    assert data["cardiologist_output"]["confidence_score"] > 0.0


def test_orchestrate_serializes_structured_rag_abstention(monkeypatch):
    async def abstaining_graph(initial_state):
        return {
            **initial_state,
            "analyst_output": None,
            "cardiologist_output": CardiologistOutput(
                auscultation_summary=(
                    "Analyse non réalisée faute de références documentaires."
                ),
                esc_guideline_references=[],
                differential_diagnosis=[],
                confidence_score=None,
                recommended_next_steps=[],
                abstained=True,
            ),
            "audit_output": None,
            "rag_decision": {
                "status": "no_documents",
                "reason": "no_documents_returned",
                "retrieved_count": 0,
                "accepted_count": 0,
                "raw_scores": [],
                "accepted_documents": [],
            },
            "retrieved_documents": [],
            "rag_abstained": True,
            "approved": False,
            "retry_count": 0,
        }

    monkeypatch.setattr(
        main_module.orchestrator_graph,
        "ainvoke",
        abstaining_graph,
    )

    response = client.post(
        "/orchestrate",
        json={"question": "Question sans références"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "rejected"
    assert data["approved"] is False
    assert data["cardiologist_output"]["abstained"] is True
    assert data["cardiologist_output"]["confidence_score"] is None
    assert data["cardiologist_output"]["esc_guideline_references"] == []
    assert data["audit_output"] is None
    assert data["rag_decision"]["status"] == "no_documents"
    assert data["retrieved_documents"] == []
    assert data["rag_abstained"] is True


def test_orchestrate_endpoint_invalid_payload():
    payload = {
        "question": "a"  # Too short (min_length=3)
    }
    response = client.post("/orchestrate", json=payload)
    assert response.status_code == 422


def test_analyze_pcg_forwards_upload_to_audio_engine(monkeypatch, audio_engine_result):
    calls = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return audio_engine_result

    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, files):
            calls["url"] = url
            calls["files"] = files
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/analyze_pcg",
        files={"audio": ("sample.wav", b"wav-data", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json() == audio_engine_result
    assert calls["url"] == main_module.settings.audio_engine_url
    assert calls["files"]["audio"][:2] == ("sample.wav", b"wav-data")


def test_analyze_pcg_rejects_invalid_audio_engine_contract(monkeypatch):
    class FakeResponse:
        status_code = 200

        def json(self):
            return {"label": 1}

    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, files):
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/analyze_pcg",
        files={"audio": ("sample.wav", b"wav-data", "audio/wav")},
    )

    assert response.status_code == 502
    assert "non conforme au contrat" in response.json()["detail"]


def install_graph_stub(monkeypatch, calls):
    async def fake_ainvoke(initial_state):
        calls["ainvoke_count"] = calls.get("ainvoke_count", 0) + 1
        calls["state"] = initial_state
        final_state = dict(initial_state)
        if final_state["audio_file"] is not None:
            audio_context = await main_module.audio_agent.run(
                audio_file=final_state["audio_file"],
                filename=final_state["audio_filename"],
                content_type=final_state["audio_content_type"],
            )
            final_state.update(
                audio_context=audio_context,
                audio_file=None,
                audio_filename=None,
                audio_content_type=None,
            )
        calls["final_state"] = final_state
        return {
            "question": final_state["question"],
            "audio_context": final_state["audio_context"],
            "approved": True,
            "retry_count": 0,
        }

    monkeypatch.setattr(main_module.orchestrator_graph, "ainvoke", fake_ainvoke)


def test_orchestrate_with_audio_passes_validated_result_to_graph(
    monkeypatch,
    audio_engine_result,
):
    calls = {}
    install_graph_stub(monkeypatch, calls)
    expected_result = AudioEngineResult.model_validate(audio_engine_result)

    class FakeAudioAgent:
        async def run(self, audio_file, filename, content_type):
            calls["audio_file"] = audio_file
            calls["filename"] = filename
            calls["content_type"] = content_type
            calls["audio_bytes"] = audio_file.read()
            audio_file.seek(0)
            return expected_result

    monkeypatch.setattr(main_module, "audio_agent", FakeAudioAgent())

    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse ce souffle cardiaque"},
        files={"audio": ("sample.wav", b"wav-data", "audio/wav")},
    )

    assert response.status_code == 200
    assert calls["ainvoke_count"] == 1
    assert calls["state"]["question"] == "Analyse ce souffle cardiaque"
    assert calls["state"]["audio_file"] is not None
    assert calls["filename"] == "sample.wav"
    assert calls["content_type"] == "audio/wav"
    assert calls["audio_bytes"] == b"wav-data"
    assert calls["final_state"]["audio_context"] is expected_result
    assert calls["final_state"]["audio_file"] is None
    assert calls["audio_file"].closed
    assert response.json()["audio_context"] == audio_engine_result


def test_orchestrate_with_audio_without_file_passes_question_only(monkeypatch):
    calls = {}
    install_graph_stub(monkeypatch, calls)

    class UnexpectedAudioAgent:
        async def run(self, **kwargs):
            pytest.fail("AudioAgent must not run when no file was uploaded")

    monkeypatch.setattr(main_module, "audio_agent", UnexpectedAudioAgent())

    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse le rythme cardiaque"},
    )

    assert response.status_code == 200
    assert calls["ainvoke_count"] == 1
    assert calls["state"]["question"] == "Analyse le rythme cardiaque"
    assert calls["state"]["audio_context"] is None


@pytest.mark.parametrize(
    ("form_data", "expected_status"),
    [
        ({}, 422),
        ({"question": "a"}, 422),
    ],
)
def test_orchestrate_with_audio_rejects_missing_or_invalid_question(
    form_data,
    expected_status,
):
    response = client.post("/orchestrate_with_audio", data=form_data)

    assert response.status_code == expected_status


def test_orchestrate_with_audio_rejects_empty_file(monkeypatch):
    class UnexpectedAudioAgent:
        async def run(self, **kwargs):
            pytest.fail("AudioAgent must not run for an empty upload")

    monkeypatch.setattr(main_module, "audio_agent", UnexpectedAudioAgent())

    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse ce souffle"},
        files={"audio": ("empty.wav", b"", "audio/wav")},
    )

    assert response.status_code == 400


@pytest.mark.parametrize(
    ("audio_error", "expected_status"),
    [
        (AudioEngineHTTPError(503, "upstream unavailable"), 503),
        (AudioEngineTimeoutError("timeout"), 504),
        (AudioEngineRequestError("connection refused"), 502),
        (AudioEngineInvalidJSONError("invalid JSON"), 502),
        (AudioEngineContractError("invalid result"), 502),
    ],
)
def test_orchestrate_with_audio_maps_audio_engine_errors(
    monkeypatch,
    audio_error,
    expected_status,
):
    async def fail_audio_analysis(**kwargs):
        raise audio_error

    monkeypatch.setattr(main_module.audio_agent, "run", fail_audio_analysis)

    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse ce souffle"},
        files={"audio": ("sample.wav", b"wav-data", "audio/wav")},
    )

    assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("llm_error", "expected_status", "expected_detail"),
    [
        (
            httpx.ReadTimeout("LLM timeout"),
            504,
            "Délai dépassé lors de la communication avec le modèle LLM",
        ),
        (
            httpx.ConnectError(
                "connection refused",
                request=httpx.Request("POST", "http://ollama:11434/api/generate"),
            ),
            503,
            "service du modèle LLM (Ollama) est indisponible",
        ),
    ],
)
def test_orchestrate_reports_llm_transport_errors(
    monkeypatch,
    llm_error,
    expected_status,
    expected_detail,
):
    async def fail_graph(initial_state):
        raise llm_error

    monkeypatch.setattr(main_module.orchestrator_graph, "ainvoke", fail_graph)

    response = client.post(
        "/orchestrate",
        json={"question": "Analyse ce souffle cardiaque"},
    )

    assert response.status_code == expected_status
    assert expected_detail in response.json()["detail"]
