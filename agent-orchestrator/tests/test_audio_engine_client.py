from io import BytesIO

import httpx
import pytest

from app.clients import audio_engine_client as audio_client_module
from app.clients.audio_engine_client import (
    AudioEngineClient,
    AudioEngineContractError,
    AudioEngineHTTPError,
    AudioEngineInvalidJSONError,
    AudioEngineRequestError,
    AudioEngineTimeoutError,
)


def install_fake_client(monkeypatch, *, response=None, request_error=None):
    calls = {}

    class FakeAsyncClient:
        def __init__(self, timeout):
            calls["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            pass

        async def post(self, url, files):
            calls["url"] = url
            calls["files"] = files
            if request_error:
                raise request_error
            return response

    monkeypatch.setattr(
        audio_client_module.httpx,
        "AsyncClient",
        FakeAsyncClient,
    )
    return calls


class FakeResponse:
    def __init__(self, payload=None, json_error=None, status_code=200):
        self.payload = payload
        self.json_error = json_error
        self.status_code = status_code
        self.text = "audio service error"

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://audio-engine:8000/predict")
            response = httpx.Response(
                self.status_code,
                request=request,
                text=self.text,
            )
            raise httpx.HTTPStatusError(
                "Audio Engine returned an error",
                request=request,
                response=response,
            )

    def json(self):
        if self.json_error:
            raise self.json_error
        return self.payload


@pytest.mark.asyncio
async def test_client_posts_file_to_predict_with_audio_field(
    monkeypatch,
    audio_engine_result,
):
    calls = install_fake_client(
        monkeypatch,
        response=FakeResponse(payload=audio_engine_result),
    )
    audio_file = BytesIO(b"wav-data")
    audio_file.seek(4)
    client = AudioEngineClient()

    result = await client.predict(
        audio_file,
        filename="sample.wav",
        content_type="audio/wav",
    )

    assert result.model_dump() == audio_engine_result
    assert calls["url"] == audio_client_module.settings.audio_engine_url
    assert calls["timeout"] == audio_client_module.settings.timeout_seconds
    assert calls["files"]["audio"] == ("sample.wav", audio_file, "audio/wav")
    assert audio_file.tell() == 0


@pytest.mark.asyncio
async def test_client_sends_seekable_file_as_httpx_multipart(
    monkeypatch,
    audio_engine_result,
):
    observed = {}

    async def handle_request(request):
        observed["url"] = str(request.url)
        observed["content_type"] = request.headers["content-type"]
        observed["body"] = await request.aread()
        return httpx.Response(200, json=audio_engine_result)

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(handle_request)
    monkeypatch.setattr(
        audio_client_module.httpx,
        "AsyncClient",
        lambda timeout: real_async_client(timeout=timeout, transport=transport),
    )

    result = await AudioEngineClient(
        endpoint="http://audio-engine:8000/predict",
        timeout=3.0,
    ).predict(
        BytesIO(b"wav-data"),
        filename="sample.wav",
        content_type="audio/wav",
    )

    assert result.schema_version == "1.0.0"
    assert observed["url"] == "http://audio-engine:8000/predict"
    assert observed["content_type"].startswith("multipart/form-data;")
    assert b'name="audio"; filename="sample.wav"' in observed["body"]
    assert b"wav-data" in observed["body"]


@pytest.mark.asyncio
async def test_client_validates_mfcc26_fallback_response(
    monkeypatch,
    audio_engine_result,
):
    fallback_result = dict(audio_engine_result)
    fallback_result["fallback_used"] = True
    fallback_result["n_cycles"] = 0
    fallback_result["member_scores"] = {}
    fallback_result["member_percentiles"] = {}
    fallback_result["score"] = {
        **audio_engine_result["score"],
        "kind": "mfcc26_reference_percentile",
    }
    install_fake_client(
        monkeypatch,
        response=FakeResponse(payload=fallback_result),
    )

    result = await AudioEngineClient().predict(
        BytesIO(b"wav-data"),
        filename="fallback.wav",
    )

    assert result.fallback_used is True
    assert result.score.kind == "mfcc26_reference_percentile"


@pytest.mark.asyncio
async def test_client_rejects_invalid_json(monkeypatch):
    install_fake_client(
        monkeypatch,
        response=FakeResponse(json_error=ValueError("invalid JSON")),
    )

    with pytest.raises(AudioEngineInvalidJSONError):
        await AudioEngineClient().predict(BytesIO(b"wav-data"), "sample.wav")


@pytest.mark.asyncio
async def test_client_rejects_invalid_contract(monkeypatch):
    install_fake_client(
        monkeypatch,
        response=FakeResponse(payload={"label": 1}),
    )

    with pytest.raises(AudioEngineContractError):
        await AudioEngineClient().predict(BytesIO(b"wav-data"), "sample.wav")


@pytest.mark.asyncio
async def test_client_reports_http_errors(monkeypatch):
    install_fake_client(
        monkeypatch,
        response=FakeResponse(status_code=503),
    )

    with pytest.raises(AudioEngineHTTPError) as exc_info:
        await AudioEngineClient().predict(BytesIO(b"wav-data"), "sample.wav")

    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_client_reports_timeouts(monkeypatch):
    install_fake_client(
        monkeypatch,
        request_error=httpx.ReadTimeout("read timed out"),
    )

    with pytest.raises(AudioEngineTimeoutError):
        await AudioEngineClient().predict(BytesIO(b"wav-data"), "sample.wav")


@pytest.mark.asyncio
async def test_client_reports_network_errors(monkeypatch):
    request = httpx.Request("POST", "http://audio-engine:8000/predict")
    install_fake_client(
        monkeypatch,
        request_error=httpx.ConnectError("connection refused", request=request),
    )

    with pytest.raises(AudioEngineRequestError):
        await AudioEngineClient().predict(BytesIO(b"wav-data"), "sample.wav")
