import logging
from app.graph.state import AgentState
from app.clients.llm_client import LLMClient
from app.schemas.models import AuditOutput
from app.tracing import tracer

logger = logging.getLogger("agent-orchestrator.auditor")


class AuditorAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def run(self, state: AgentState) -> AgentState:
        logger.info("Running AuditorAgent...")
        cardio_out = state.get("cardiologist_output")
        docs = state.get("retrieved_documents", [])
        trace = state.get("trace")
        
        # Increment retry count
        current_retries = state.get("retry_count", 0)

        with tracer.span(name="AuditorAgent.run", trace=trace, input_data={"retry_count": current_retries}):
            docs_str = "\n".join(d.get("content", "") for d in docs)
            cardio_str = cardio_out.model_dump_json(indent=2) if cardio_out else "N/A"

            prompt = f"""
Tu es un Agent Auditeur de Qualité et Sécurité Médicale (Guardrails & Governance).

Rôle : Audite l'analyse cardiologique produite ci-dessous et vérifie la conformité aux exigences :
1. Ancrage RAG : Les affirmations sont-elles supportées par les directives ESC ci-jointes ?
2. Conduite Sécurité : La clause de non-responsabilité (disclaimer) est-elle présente et explicite ?
3. Absence de diagnostic arbitraire : L'analyse évite-t-elle de délivrer une ordonnance ou un diagnostic médical définitif sans examen direct ?

Directives ESC d'origine :
{docs_str}

Analyse Cardiologue à auditer :
{cardio_str}

Génère une réponse structurée au format AuditOutput avec approved (True/False), rag_grounded (True/False), safety_compliant (True/False), critique_notes, et score (0.0 à 1.0).
"""
            audit_out: AuditOutput = await self.llm.generate_structured(prompt, AuditOutput)
            
            # Enforce strict code-level guardrail checks in addition to LLM response
            if cardio_out and not cardio_out.disclaimer:
                audit_out.safety_compliant = False
                audit_out.approved = False
                audit_out.critique_notes += " [Guardrail Code]: Clause de non-responsabilité manquante."

            state["audit_output"] = audit_out
            state["approved"] = audit_out.approved
            state["audit_feedback"] = audit_out.critique_notes if not audit_out.approved else None
            state["retry_count"] = current_retries if audit_out.approved else current_retries + 1

        return state