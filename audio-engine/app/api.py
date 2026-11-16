"""FastAPI wrapper around the PCG inference service."""

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

try:
    from .inference_service import predict_recording
except ImportError:
    from inference_service import predict_recording  # type: ignore


app = FastAPI(title="PCG inference service")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    audio: UploadFile = File(...),
    bundle_dir: str = "final_bundle",
    operating_point: str = "youden",
) -> dict:
    suffix = Path(audio.filename or "").suffix or ".wav"
    temporary_path: str | None = None
    try:
        data = await audio.read()
        if not data:
            raise HTTPException(status_code=400, detail="Le fichier audio est vide")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            temporary.write(data)
            temporary_path = temporary.name
        return predict_recording(temporary_path, bundle_dir, operating_point)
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
