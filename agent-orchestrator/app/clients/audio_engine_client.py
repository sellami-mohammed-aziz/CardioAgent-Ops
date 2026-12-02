"""HTTP client for the Audio Engine prediction endpoint."""

from typing import BinaryIO

import httpx
from pydantic import ValidationError

from app.config import settings
from app.schemas.audio_contract import AudioEngineResult


class AudioEngineError(RuntimeError):
    """Base error for Audio Engine communication and response failures."""


class AudioEngineHTTPError(AudioEngineError):
    def __init__(self, status_code: int, response_text: str):
        self.status_code = status_code
        self.response_text = response_text
        super().__init__(f"Audio Engine returned HTTP {status_code}: {response_text}")


class AudioEngineTimeoutError(AudioEngineError):
    """The Audio Engine request exceeded its configured timeout."""


class AudioEngineRequestError(AudioEngineError):
    """The request could not be completed due to a transport error."""


class AudioEngineInvalidJSONError(AudioEngineError):
    """The Audio Engine response body is not valid JSON."""


class AudioEngineContractError(AudioEngineError):
    """The Audio Engine response does not satisfy AudioEngineResult."""


class AudioEngineClient:
    def __init__(
        self,
        endpoint: str | None = None,
        timeout: float | None = None,
    ):
        self.endpoint = endpoint or settings.audio_engine_url
        self.timeout = settings.timeout_seconds if timeout is None else timeout

    async def predict(
        self,
        audio_file: BinaryIO,
        filename: str,
        content_type: str | None = None,
    ) -> AudioEngineResult:
        try:
            audio_file.seek(0)
        except (OSError, ValueError) as exc:
            raise AudioEngineRequestError("Audio input must be a seekable binary file") from exc

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    self.endpoint,
                    files={
                        "audio": (
                            filename,
                            audio_file,
                            content_type or "application/octet-stream",
                        )
                    },
                )
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise AudioEngineTimeoutError("Audio Engine request timed out") from exc
        except httpx.HTTPStatusError as exc:
            raise AudioEngineHTTPError(
                exc.response.status_code,
                exc.response.text,
            ) from exc
        except httpx.RequestError as exc:
            raise AudioEngineRequestError("Audio Engine request failed") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise AudioEngineInvalidJSONError(
                "Audio Engine returned invalid JSON"
            ) from exc

        try:
            return AudioEngineResult.model_validate(payload)
        except ValidationError as exc:
            raise AudioEngineContractError(
                "Audio Engine response does not match AudioEngineResult"
            ) from exc
