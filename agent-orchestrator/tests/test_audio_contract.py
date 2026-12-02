import json

import pytest
from pydantic import ValidationError

from app.schemas.audio_contract import AudioEngineResult


def test_valid_cycle_result(audio_engine_result):
    payload = {**audio_engine_result, "signal_duration_seconds": 6.5}
    result = AudioEngineResult.model_validate(payload)
    assert result.score.kind == "mean_member_reference_percentiles"
    assert result.n_cycles == 2
    assert result.signal_duration_seconds == 6.5


def test_valid_mfcc26_fallback_result(audio_engine_result):
    payload = dict(audio_engine_result)
    payload["fallback_used"] = True
    payload["n_cycles"] = 0
    payload["member_scores"] = {}
    payload["member_percentiles"] = {}
    payload["score"] = {
        **audio_engine_result["score"],
        "kind": "mfcc26_reference_percentile",
    }

    result = AudioEngineResult.model_validate(payload)
    assert result.score.kind == "mfcc26_reference_percentile"
    assert result.member_scores == {}


def test_rejects_label_and_class_mismatch(audio_engine_result):
    payload = {**audio_engine_result, "predicted_class": "normal"}
    with pytest.raises(ValidationError):
        AudioEngineResult.model_validate(payload)


def test_rejects_label_that_disagrees_with_score_threshold(audio_engine_result):
    payload = {
        **audio_engine_result,
        "label": 0,
        "predicted_class": "normal",
    }
    with pytest.raises(ValidationError):
        AudioEngineResult.model_validate(payload)


def test_rejects_cycle_score_that_disagrees_with_member_percentiles(audio_engine_result):
    payload = {
        **audio_engine_result,
        "score": {**audio_engine_result["score"], "value": 0.74},
    }
    with pytest.raises(ValidationError):
        AudioEngineResult.model_validate(payload)


def test_rejects_score_outside_unit_interval(audio_engine_result):
    payload = {
        **audio_engine_result,
        "score": {**audio_engine_result["score"], "value": 1.01},
    }
    with pytest.raises(ValidationError):
        AudioEngineResult.model_validate(payload)


def test_rejects_unknown_operating_point(audio_engine_result):
    payload = {
        **audio_engine_result,
        "score": {**audio_engine_result["score"], "operating_point": "unknown"},
    }
    with pytest.raises(ValidationError):
        AudioEngineResult.model_validate(payload)


def test_rejects_missing_required_field(audio_engine_result):
    payload = {key: value for key, value in audio_engine_result.items() if key != "schema_version"}
    with pytest.raises(ValidationError):
        AudioEngineResult.model_validate(payload)


@pytest.mark.parametrize("forbidden_field", ["best_model", "probabilities"])
def test_rejects_forbidden_fields(audio_engine_result, forbidden_field):
    payload = {**audio_engine_result, forbidden_field: {}}
    with pytest.raises(ValidationError):
        AudioEngineResult.model_validate(payload)


def test_final_contract_does_not_expose_audio_path(audio_engine_result):
    payload = AudioEngineResult.model_validate(audio_engine_result).model_dump()
    assert "audio_path" not in payload
    assert "audio_path" not in payload["extensions"]


def test_contract_json_serialization_round_trip(audio_engine_result):
    result = AudioEngineResult.model_validate(audio_engine_result)
    serialized = result.model_dump_json()
    deserialized = AudioEngineResult.model_validate_json(serialized)

    assert deserialized == result
    assert json.loads(serialized)["score"]["value"] == 0.75
