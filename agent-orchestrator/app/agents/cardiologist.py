import logging
from app.graph.state import AgentState
from app.clients.llm_client import LLMClient
from app.clients.vector_db_client import VectorDBClient
from app.config import settings
from app.rag.relevance import evaluate_relevance
from app.schemas.models import CardiologistOutput
from app.tracing import tracer

logger = logging.getLogger("agent-orchestrator.cardiologist")


class CardiologistAgent:
    def __init__(self, llm: LLMClient, vector_db: VectorDBClient):
        self.llm = llm
        self.vector_db = vector_db

    async def run(self, state: AgentState) -> AgentState:
        logger.info("Running CardiologistAgent (RAG)...")
        question = state.get("question", "")
        audio_ctx = state.get("audio_context")
        analyst_out = state.get("analyst_output")
        audit_feedback = state.get("audit_feedback")
        trace = state.get("trace")

        with tracer.span(name="CardiologistAgent.run", trace=trace, input_data={"search_query": analyst_out.rag_search_query if analyst_out else question}):
            search_query = analyst_out.rag_search_query if analyst_out else question
            state["rag_abstained"] = False
            documents = await self.vector_db.search(query=search_query, top_k=3)
            decision = evaluate_relevance(
                documents,
                settings.rag_min_relevance_score,
            )
            state["rag_decision"] = decision
            accepted_documents = decision["accepted_documents"]
            state["retrieved_documents"] = accepted_documents

            if decision["status"] != "available":
                logger.warning(
                    "RAG abstention: status=%s reason=%s retrieved=%s accepted=%s",
                    decision["status"],
                    decision["reason"],
                    decision["retrieved_count"],
                    decision["accepted_count"],
                )
                state["rag_abstained"] = True
                state["approved"] = False
                state["audit_output"] = None
                state["audit_feedback"] = None
                if decision["status"] == "no_documents":
                    abstention_summary = (
                        "Analyse non réalisée : aucune référence documentaire n'a été "
                        "retrouvée."
                    )
                elif decision["reason"] == "relevance_threshold_not_configured":
                    abstention_summary = (
                        "Analyse non réalisée : des documents ont été récupérés, mais "
                        "aucun seuil de pertinence calibré n'est configuré; ils ne "
                        "peuvent pas être considérés comme suffisamment pertinents."
                    )
                else:
                    abstention_summary = (
                        "Analyse non réalisée : aucun document récupéré n'a satisfait "
                        "le critère de pertinence configuré."
                    )
                state["cardiologist_output"] = CardiologistOutput(
                    auscultation_summary=(
                        f"{abstention_summary} Aucun constat clinique, diagnostic ou "
                        "recommandation n'est formulé."
                    ),
                    esc_guideline_references=[],
                    differential_diagnosis=[],
                    confidence_score=None,
                    recommended_next_steps=[],
                    abstained=True,
                )
                return state

            docs_context = "\n\n".join(
                f"--- Document [{doc.get('id', 'ESC')}] ({doc.get('source', 'ESC Guidelines')}) ---\n{doc.get('content', '')}"
                for doc in accepted_documents
            )

            audio_summary = (
                f"Classification Audio : {audio_ctx.predicted_class} "
                f"(label={audio_ctx.label}, score non probabiliste={audio_ctx.score.value}, "
                f"type={audio_ctx.score.kind}, seuil={audio_ctx.score.threshold}, "
                f"point={audio_ctx.score.operating_point}, fallback={audio_ctx.fallback_used})"
                if audio_ctx else "Aucune donnée audio directe fournie."
            )

            feedback_prompt = f"\nREMARQUES DE L'AUDITEUR À CORRIGER :\n{audit_feedback}\n" if audit_feedback else ""

            prompt = f"""
Tu es un Agent Cardiologue Spécialisé.

Rôle : Fournis une évaluation médicale basée sur l'auscultation audio et les recommandations cliniques officielles de la Société Européenne de Cardiologie (ESC).

{feedback_prompt}
Question du patient / clinicien :
{question}

Synthèse de l'Analyst :
{analyst_out.problem_summary if analyst_out else 'N/A'}

Données Acoustiques Audio Engine :
{audio_summary}

Directives Médicales ESC Récupérées par RAG :
{docs_context}

Consignes impératives :
1. Corréler les anomalies acoustiques avec les directives ESC.
2. Indiquer un score de confiance raisonnable.
3. Proposer des examens complémentaires recommandés (ex: Échocardiographie ETT).
4. Inclure impérativement un disclaimer indiquant qu'il s'agit d'une aide décisionnelle.

Génère une réponse structurée au format CardiologistOutput.
"""
            cardiologist_out: CardiologistOutput = await self.llm.generate_structured(prompt, CardiologistOutput)
            if cardiologist_out.confidence_score is None:
                raise ValueError(
                    "Cardiologist response must include confidence when references are available"
                )
            cardiologist_out.abstained = False
            state["cardiologist_output"] = cardiologist_out

        return state