import os
from pathlib import Path
from typing import Any, BinaryIO

import httpx
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

AGENT_ORCHESTRATOR_URL = os.getenv(
    "AGENT_ORCHESTRATOR_URL", "http://agent-orchestrator:8000"
).rstrip("/")
APP_DIR = Path(__file__).resolve().parent
MultipartValue = tuple[None, str] | tuple[str, bytes | BinaryIO, str]

app = FastAPI(
    title="PCG Cardiology API Gateway",
    version="0.2.0",
)

app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


@app.get("/", response_class=HTMLResponse)
def home():
    html_path = APP_DIR / "templates" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
async def health_check() -> Any:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{AGENT_ORCHESTRATOR_URL}/health")
    except httpx.RequestError as exc:
        return JSONResponse(
            status_code=503,
            content={
                "status": "degraded",
                "gateway": {"status": "ok"},
                "agent_orchestrator": {"status": "unreachable", "detail": str(exc)},
            },
        )

    if not response.is_success:
        return JSONResponse(
            status_code=503,
            content={
                "status": "degraded",
                "gateway": {"status": "ok"},
                "agent_orchestrator": {
                    "status": "unhealthy",
                    "http_status": response.status_code,
                },
            },
        )

    return {
        "status": "ok",
        "gateway": {"status": "ok"},
        "agent_orchestrator": {"status": "ok"},
    }


async def _forward_response(
    path: str,
    *,
    json_payload: dict[str, Any] | None = None,
    files: dict[str, MultipartValue] | None = None,
) -> Any:
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                f"{AGENT_ORCHESTRATOR_URL}{path}",
                json=json_payload,
                files=files,
            )
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Le service agent-orchestrator est indisponible : {exc}",
        ) from exc

    try:
        content = response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Réponse JSON invalide du service agent-orchestrator",
        ) from exc

    if response.status_code >= 400:
        detail = content.get("detail", content) if isinstance(content, dict) else content
        return JSONResponse(status_code=response.status_code, content={"detail": detail})
    return content


async def _analyze(audio: UploadFile) -> Any:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Le fichier audio est vide")

    filename = audio.filename or "audio.wav"
    files = {
        "audio": (
            filename,
            audio_bytes,
            audio.content_type or "application/octet-stream",
        )
    }
    return await _forward_response("/analyze_pcg", files=files)


@app.post("/orchestrate")
async def orchestrate(payload: dict[str, Any] = Body(...)) -> Any:
    return await _forward_response("/orchestrate", json_payload=payload)


@app.post("/orchestrate_with_audio")
async def orchestrate_with_audio(
    question: str = Form(..., min_length=3, max_length=2000),
    audio: UploadFile | None = File(default=None),
) -> Any:
    files: dict[str, MultipartValue] = {"question": (None, question)}
    if audio is not None:
        if not await audio.read(1):
            raise HTTPException(status_code=400, detail="Le fichier audio est vide")
        await audio.seek(0)
        files["audio"] = (
            audio.filename or "audio.wav",
            audio.file,
            audio.content_type or "application/octet-stream",
        )

    return await _forward_response(
        "/orchestrate_with_audio",
        files=files,
    )


@app.post("/predict")
async def predict(audio: UploadFile = File(...)) -> Any:
    return await _analyze(audio)


@app.post("/analyze_pcg")
async def analyze_pcg(file: UploadFile = File(...)) -> Any:
    return await _analyze(file)
