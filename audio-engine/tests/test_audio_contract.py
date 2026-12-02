from app.inference_service import _contract_result


def test_inference_result_is_emitted_as_contract_without_temporary_path():
    result = _contract_result(
        label=1,
        ensemble_score=0.75,
        threshold=0.61,
        operating_point="youden",
        fallback_used=False,
        n_cycles=2,
        member_scores={
            "xgb_cycles_all": 0.4,
            "svm_agg": 0.5,
            "resnet18": 0.6,
        },
        member_percentiles={
            "xgb_cycles_all": 0.7,
            "svm_agg": 0.8,
            "resnet18": 0.75,
        },
        mfcc26_fallback_score=0.55,
    )

    assert result["schema_version"] == "1.0.0"
    assert result["score"]["value"] == 0.75
    assert result["score"]["kind"] == "mean_member_reference_percentiles"
    assert "audio_path" not in result
    assert "best_model" not in result
    assert "probabilities" not in result
