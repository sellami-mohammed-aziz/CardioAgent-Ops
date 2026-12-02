"""API HTTP du moteur d'inférence PCG."""

import logging
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from pydantic import ValidationError

from .audio_contract import AudioEngineResult
from .inference_service import DEFAULT_BUNDLE_DIR, predict_recording


LOGGER = logging.getLogger(__name__)
RESULT_SERVICE_URL = os.getenv("RESULT_SERVICE_URL")

app = FastAPI(title="PCG inference service")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "audio-engine"}


async def _publish_result(result: dict[str, Any]) -> None:
    """Publie un résultat sans rendre l'envoi bloquant pour la prédiction."""
    if not RESULT_SERVICE_URL:
        return
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(RESULT_SERVICE_URL, json=result)
            response.raise_for_status()
    except (httpx.HTTPError, OSError) as exc:
        LOGGER.warning(
            "Publication du résultat impossible vers %s : %s",
            RESULT_SERVICE_URL,
            exc,
        )


@app.post("/predict", response_model=AudioEngineResult)
async def predict(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    operating_point: str = "youden",
) -> AudioEngineResult:
    filename = audio.filename or ""
    suffix = Path(filename).suffix or ".wav"
    temporary_path: str | None = None
    try:
        data = await audio.read()
        if not data:
            raise HTTPException(status_code=400, detail="Le fichier audio est vide")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            temporary.write(data)
            temporary_path = temporary.name

        try:
            result = AudioEngineResult.model_validate(
                predict_recording(temporary_path, DEFAULT_BUNDLE_DIR, operating_point)
            ).model_copy(update={"request_id": str(uuid.uuid4())})
        except ValidationError as exc:
            LOGGER.exception("Audio Engine produced an invalid contract response")
            raise HTTPException(
                status_code=500,
                detail="Réponse Audio Engine non conforme au contrat",
            ) from exc
        payload = result.model_dump(mode="json")
        background_tasks.add_task(_publish_result, payload)
        return result
    except HTTPException:
        raise
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if temporary_path:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass
