"""Audio agent independent of the LangGraph workflow."""

from typing import BinaryIO

from app.clients.audio_engine_client import AudioEngineClient
from app.schemas.audio_contract import AudioEngineResult


class AudioAgent:
    def __init__(self, audio_engine_client: AudioEngineClient):
        self.audio_engine_client = audio_engine_client

    async def run(
        self,
        audio_file: BinaryIO,
        filename: str,
        content_type: str | None = None,
    ) -> AudioEngineResult:
        return await self.audio_engine_client.predict(
            audio_file=audio_file,
            filename=filename,
            content_type=content_type,
        )
