import os
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

AUDIO_ENGINE_URL = os.getenv(
    "AUDIO_ENGINE_URL", "http://audio-engine:8000/predict"
).rstrip("/")
AUDIO_ENGINE_HEALTH_URL = (
    AUDIO_ENGINE_URL[:-len("/predict")] + "/health"
    if AUDIO_ENGINE_URL.endswith("/predict")
    else AUDIO_ENGINE_URL + "/health"
)

app = FastAPI(
    title="PCG Cardiology API Gateway",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/", response_class=HTMLResponse)
def home():
    html_path = Path("app/templates/index.html")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
async def health_check() -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(AUDIO_ENGINE_HEALTH_URL)
        audio_engine = {
            "status": "ok" if response.is_success else "unhealthy",
            "http_status": response.status_code,
        }
    except httpx.RequestError as exc:
        audio_engine = {"status": "unreachable", "detail": str(exc)}
    return {
        "status": "ok" if audio_engine["status"] == "ok" else "degraded",
        "gateway": {"status": "ok"},
        "audio_engine": audio_engine,
    }


async def _predict(audio: UploadFile) -> Any:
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
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(AUDIO_ENGINE_URL, files=files)
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Le service audio-engine est indisponible : {exc}",
        ) from exc

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        return JSONResponse(status_code=response.status_code, content={"detail": detail})

    try:
        return response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Réponse JSON invalide du service audio-engine",
        ) from exc


@app.post("/predict")
async def predict(audio: UploadFile = File(...)) -> Any:
    return await _predict(audio)


@app.post("/analyze_pcg")
async def analyze_pcg(file: UploadFile = File(...)) -> Any:
    """Conserve l'ancienne route utilisée par l'interface web."""
    return await _predict(file)