from typing import TypedDict, List, Dict, Any, Optional
from app.schemas.models import AudioFeatureContext, AnalystOutput, CardiologistOutput, AuditOutput


class AgentState(TypedDict, total=False):
    # Entrées de la requête
    question: str
    audio_context: Optional[AudioFeatureContext]

    # Analyse initiale (Analyste)
    analyst_output: Optional[AnalystOutput]

    # RAG documents récupérés (Vector DB)
    retrieved_documents: List[Dict[str, Any]]

    # Diagnostic médical (Cardiologue RAG)
    cardiologist_output: Optional[CardiologistOutput]

    # Résultat d'audit (Auditeur)
    audit_output: Optional[AuditOutput]

    # Contrôle de flux et boucles
    approved: bool
    retry_count: int
    audit_feedback: Optional[str]
    errors: List[str]