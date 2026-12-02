from io import BytesIO

import pytest

from app.agents.audio_agent import AudioAgent
from app.schemas.audio_contract import AudioEngineResult


@pytest.mark.asyncio
async def test_audio_agent_returns_the_validated_client_result(
    audio_engine_result,
):
    expected = AudioEngineResult.model_validate(audio_engine_result)
    calls = {}

    class FakeAudioEngineClient:
        async def predict(self, audio_file, filename, content_type):
            calls["audio_file"] = audio_file
            calls["filename"] = filename
            calls["content_type"] = content_type
            return expected

    audio_file = BytesIO(b"wav-data")
    result = await AudioAgent(FakeAudioEngineClient()).run(
        audio_file,
        filename="sample.wav",
        content_type="audio/wav",
    )

    assert result is expected
    assert calls == {
        "audio_file": audio_file,
        "filename": "sample.wav",
        "content_type": "audio/wav",
    }
