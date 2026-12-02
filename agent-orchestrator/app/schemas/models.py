from typing import Any, Literal, Optional, List, Dict
from pydantic import BaseModel, ConfigDict, Field
from app.schemas.audio_contract import AudioEngineResult


# Keep the existing import name for callers while enforcing the Audio Engine contract.
AudioFeatureContext = AudioEngineResult


class UserRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Clinical query or audio description request"
    )
    audio_context: Optional[AudioEngineResult] = Field(
        default=None,
        description="Audio engine features and predictions if available"
    )
    patient_id: Optional[str] = Field(default=None)
    patient_age: Optional[int] = Field(default=None, ge=0, le=120)


class AnalystOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    problem_summary: str = Field(..., description="Summary of the main clinical concern")
    key_symptoms_and_features: List[str] = Field(default_factory=list, description="Extracted clinical & acoustic features")
    rag_search_query: str = Field(..., description="Target search query formulated for vector-db RAG search")
    urgency_level: str = Field(default="MEDIUM", description="Assessed urgency level: LOW, MEDIUM, or HIGH")


class CardiologistOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auscultation_summary: str = Field(..., description="Cardiological analysis of acoustic signal & clinical query")
    esc_guideline_references: List[str] = Field(default_factory=list, description="Relevant ESC directives referenced")
    differential_diagnosis: List[str] = Field(default_factory=list, description="Potential differential hypotheses")
    confidence_score: Optional[float] = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence level; None when no clinical assessment was made",
    )
    recommended_next_steps: List[str] = Field(default_factory=list, description="Follow-up diagnostic recommendations")
    abstained: bool = Field(
        default=False,
        description="True when no clinical assessment was made because references were unavailable",
    )
    disclaimer: str = Field(
        default="Assistance décisionnelle médicale. Ne remplace pas un avis cardiologique définitif.",
        description="Mandatory non-diagnostic legal disclaimer"
    )


class AuditOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool = Field(..., description="True if output passes all safety and grounding checks")
    rag_grounded: bool = Field(..., description="True if findings are supported by ESC RAG context")
    safety_compliant: bool = Field(..., description="True if non-diagnostic disclaimer is present")
    critique_notes: str = Field(..., description="Auditor review comments and rationale")
    score: float = Field(..., ge=0.0, le=1.0, description="Overall compliance score")


class RAGDecisionOutput(BaseModel):
    status: Literal["available", "no_documents", "insufficient_relevance"]
    reason: str
    retrieved_count: int = Field(..., ge=0)
    accepted_count: int = Field(..., ge=0)
    raw_scores: List[float] = Field(default_factory=list)


class OrchestrationResponse(BaseModel):
    status: str = Field(..., description="Execution status: success or rejected")
    question: str
    audio_context: Optional[AudioEngineResult] = None
    analyst_output: Optional[AnalystOutput] = None
    cardiologist_output: Optional[CardiologistOutput] = None
    audit_output: Optional[AuditOutput] = None
    rag_decision: Optional[RAGDecisionOutput] = None
    retrieved_documents: List[Dict[str, Any]] = Field(default_factory=list)
    rag_abstained: bool = False
    approved: bool = False
    total_retries: int = 0
    execution_mode: str = Field(default="live", description="Indicates whether execution was live or mock fallback")