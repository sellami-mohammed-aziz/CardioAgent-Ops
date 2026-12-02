from typing import BinaryIO, TypedDict, List, Dict, Any, Optional
from app.schemas.models import AudioFeatureContext, AnalystOutput, CardiologistOutput, AuditOutput
from app.rag.relevance import RelevanceDecision


class AgentState(TypedDict, total=False):
    # Entrées de la requête
    question: str
    audio_context: Optional[AudioFeatureContext]
    # Request-scoped seekable stream; the audio node clears it before downstream nodes.
    audio_file: Optional[BinaryIO]
    audio_filename: Optional[str]
    audio_content_type: Optional[str]

    # Analyse initiale (Analyste)
    analyst_output: Optional[AnalystOutput]

    # RAG documents récupérés (Vector DB)
    retrieved_documents: List[Dict[str, Any]]
    rag_abstained: bool
    rag_decision: Optional[RelevanceDecision]

    # Diagnostic médical (Cardiologue RAG)
    cardiologist_output: Optional[CardiologistOutput]

    # Résultat d'audit (Auditeur)
    audit_output: Optional[AuditOutput]

    # Contrôle de flux et boucles
    approved: bool
    retry_count: int
    audit_feedback: Optional[str]
    errors: List[str]