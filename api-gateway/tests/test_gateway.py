import httpx
import pytest
from fastapi.testclient import TestClient

from app import main as main_module


client = TestClient(main_module.app)


def test_audio_upload_is_forwarded_to_orchestrator(monkeypatch):
    calls = {}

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

        async def post(self, url, json=None, files=None):
            calls["url"] = url
            calls["files"] = files
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/analyze_pcg",
        files={"file": ("sample.wav", b"wav-data", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json() == {"label": 1}
    assert calls["url"] == "http://agent-orchestrator:8000/analyze_pcg"
    assert calls["files"]["audio"][:2] == ("sample.wav", b"wav-data")


def test_existing_predict_route_keeps_audio_forwarding(monkeypatch):
    calls = {}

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

        async def post(self, url, json=None, files=None):
            calls["url"] = url
            calls["files"] = files
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/predict",
        files={"audio": ("sample.wav", b"wav-data", "audio/wav")},
    )

    assert response.status_code == 200
    assert calls["url"] == "http://agent-orchestrator:8000/analyze_pcg"
    assert calls["files"]["audio"][:2] == ("sample.wav", b"wav-data")


def test_orchestrate_with_audio_forwards_question_and_file_stream(monkeypatch):
    calls = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"status": "success"}

    class FakeAsyncClient:
        def __init__(self, timeout):
            calls["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, json=None, files=None):
            calls.update(url=url, json=json, files=files)
            if files:
                question_field = files["question"]
                calls["question_value"] = question_field[1]
                if "audio" in files:
                    audio_file = files["audio"][1]
                    calls["file_bytes"] = audio_file.read()
                    audio_file.seek(0)
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse ce souffle cardiaque"},
        files={"audio": ("sample.wav", b"wav-data", "audio/wav")},
    )

    assert response.status_code == 200
    assert calls["url"] == "http://agent-orchestrator:8000/orchestrate_with_audio"
    assert calls["question_value"] == "Analyse ce souffle cardiaque"
    filename, audio_file, content_type = calls["files"]["audio"]
    assert (filename, content_type) == ("sample.wav", "audio/wav")
    assert calls["file_bytes"] == b"wav-data"
    assert calls["timeout"] == 300.0


def test_orchestrate_with_audio_serializes_multipart_fields(monkeypatch):
    observed = {}
    real_async_client = httpx.AsyncClient

    async def handle_request(request):
        observed["content_type"] = request.headers["content-type"]
        observed["body"] = await request.aread()
        return httpx.Response(200, json={"status": "success"})

    transport = httpx.MockTransport(handle_request)
    monkeypatch.setattr(
        main_module.httpx,
        "AsyncClient",
        lambda timeout: real_async_client(timeout=timeout, transport=transport),
    )

    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse ce souffle cardiaque"},
        files={"audio": ("sample.wav", b"wav-data", "audio/wav")},
    )

    assert response.status_code == 200
    assert observed["content_type"].startswith("multipart/form-data;")
    assert b'name="question"' in observed["body"]
    assert b"Analyse ce souffle cardiaque" in observed["body"]
    assert b'name="audio"; filename="sample.wav"' in observed["body"]
    assert b"wav-data" in observed["body"]


def test_orchestrate_with_audio_accepts_question_without_file(monkeypatch):
    calls = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"status": "success"}

    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, json=None, files=None):
            calls.update(url=url, json=json, files=files)
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse les bruits du coeur"},
    )

    assert response.status_code == 200
    assert calls["files"]["question"] == (None, "Analyse les bruits du coeur")


def test_orchestrate_with_audio_preserves_complete_pipeline_response(monkeypatch):
    pipeline_response = {
        "status": "success",
        "approved": True,
        "audio_context": {"predicted_class": "normal"},
        "rag_decision": {
            "status": "available",
            "retrieved_count": 2,
            "accepted_count": 1,
        },
        "retrieved_documents": [{"title": "ESC guideline", "score": 0.81}],
    }

    class FakeResponse:
        status_code = 200

        def json(self):
            return pipeline_response

    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, json=None, files=None):
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse ce souffle cardiaque"},
    )

    assert response.status_code == 200
    assert response.json() == pipeline_response


@pytest.mark.parametrize(
    "form_data",
    [
        {},
        {"question": "a"},
    ],
)
def test_orchestrate_with_audio_rejects_missing_or_invalid_question(form_data):
    response = client.post("/orchestrate_with_audio", data=form_data)

    assert response.status_code == 422


def test_orchestrate_with_audio_rejects_empty_file():
    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse ce souffle"},
        files={"audio": ("empty.wav", b"", "audio/wav")},
    )

    assert response.status_code == 400


def test_orchestrate_with_audio_propagates_remote_http_error(monkeypatch):
    class FakeResponse:
        status_code = 503

        def json(self):
            return {"detail": "upstream unavailable"}

    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, json=None, files=None, data=None):
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse ce souffle"},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "upstream unavailable"}


@pytest.mark.parametrize(
    "request_error",
    [
        httpx.ReadTimeout("gateway timeout"),
        httpx.ConnectError(
            "connection refused",
            request=httpx.Request(
                "POST",
                "http://agent-orchestrator:8000/orchestrate_with_audio",
            ),
        ),
    ],
)
def test_orchestrate_with_audio_maps_timeout_and_network_errors(
    monkeypatch,
    request_error,
):
    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, json=None, files=None, data=None):
            raise request_error

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/orchestrate_with_audio",
        data={"question": "Analyse ce souffle"},
    )

    assert response.status_code == 502


def test_existing_orchestrate_route_keeps_json_forwarding(monkeypatch):
    calls = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"status": "success"}

    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, json=None, files=None):
            calls.update(url=url, json=json, files=files)
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)
    payload = {"question": "Analyse le rythme cardiaque"}

    response = client.post("/orchestrate", json=payload)

    assert response.status_code == 200
    assert calls["url"] == "http://agent-orchestrator:8000/orchestrate"
    assert calls["json"] == payload
