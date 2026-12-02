"""Orchestrator-side validation of the Audio Engine's versioned JSON contract."""

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, model_validator


UnitScore = Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
NonNegativeFinite = Annotated[FiniteFloat, Field(ge=0.0)]
OperatingPoint = Literal["youden", "sens_ge_080", "sens_ge_085", "sens_ge_090"]
CycleMember = Literal["xgb_cycles_all", "svm_agg", "resnet18"]


class AudioScore(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    value: UnitScore = Field(
        description="The engine's ensemble score, not a probability."
    )
    kind: Literal[
        "mean_member_reference_percentiles",
        "mfcc26_reference_percentile",
    ]
    threshold: UnitScore = Field(description="Threshold used for this classification.")
    operating_point: OperatingPoint
    threshold_basis: Literal["observed_current_behavior_not_clinically_calibrated"] = Field(
        description="Observed current engine behavior; not clinically calibrated."
    )


class AudioEngineResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal["1.0.0"]
    label: Annotated[StrictInt, Field(ge=0, le=1)]
    predicted_class: Literal["normal", "abnormal"]
    score: AudioScore
    fallback_used: bool
    n_cycles: Annotated[StrictInt, Field(ge=0)]
    member_scores: dict[CycleMember, UnitScore]
    member_percentiles: dict[CycleMember, UnitScore]
    mfcc26_fallback_score: UnitScore
    signal_duration_seconds: NonNegativeFinite | None = None
    request_id: str | None = Field(default=None, min_length=1)
    extensions: dict[str, Any]

    @model_validator(mode="after")
    def validate_result_consistency(self) -> "AudioEngineResult":
        expected_class = "abnormal" if self.label == 1 else "normal"
        if self.predicted_class != expected_class:
            raise ValueError("predicted_class must match label")
        if self.label != int(self.score.value >= self.score.threshold):
            raise ValueError("label must match score and threshold")

        if self.fallback_used:
            if self.score.kind != "mfcc26_reference_percentile":
                raise ValueError("Fallback results require the MFCC26 score kind")
            if self.n_cycles != 0 or self.member_scores or self.member_percentiles:
                raise ValueError("Fallback results must not contain cycle members")
        else:
            expected_members = {"xgb_cycles_all", "svm_agg", "resnet18"}
            if self.score.kind != "mean_member_reference_percentiles":
                raise ValueError("Cycle results require the mean member percentile score kind")
            if self.n_cycles < 1:
                raise ValueError("Cycle results require at least one cycle")
            if set(self.member_scores) != expected_members:
                raise ValueError("Cycle results require scores for all ensemble members")
            if set(self.member_percentiles) != expected_members:
                raise ValueError("Cycle results require percentiles for all ensemble members")
            mean_percentile = sum(self.member_percentiles.values()) / len(expected_members)
            if not math.isclose(self.score.value, mean_percentile, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Cycle score must match the mean member reference percentile")
        return self
