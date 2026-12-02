"""FastAPI wrapper around the PCG inference service."""

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import ValidationError

from .audio_contract import AudioEngineResult
from .inference_service import DEFAULT_BUNDLE_DIR, predict_recording


app = FastAPI(title="PCG inference service")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=AudioEngineResult)
async def predict(
    audio: UploadFile = File(...),
    bundle_dir: str = str(DEFAULT_BUNDLE_DIR),
    operating_point: str = "youden",
) -> AudioEngineResult:
    suffix = Path(audio.filename or "").suffix or ".wav"
    temporary_path: str | None = None
    try:
        data = await audio.read()
        if not data:
            raise HTTPException(status_code=400, detail="Le fichier audio est vide")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            temporary.write(data)
            temporary_path = temporary.name
        return AudioEngineResult.model_validate(
            predict_recording(temporary_path, bundle_dir, operating_point)
        )
    except HTTPException:
        raise
    except ValidationError as exc:
        raise HTTPException(
            status_code=500,
            detail="Réponse Audio Engine non conforme au contrat",
        ) from exc
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if temporary_path:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass
