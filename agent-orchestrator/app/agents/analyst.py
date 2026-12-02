import logging
from app.graph.state import AgentState
from app.clients.llm_client import LLMClient
from app.schemas.models import AnalystOutput
from app.tracing import tracer

logger = logging.getLogger("agent-orchestrator.analyst")


class AnalystAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def run(self, state: AgentState) -> AgentState:
        logger.info("Running AnalystAgent...")
        question = state.get("question", "")
        audio_ctx = state.get("audio_context")
        trace = state.get("trace")

        audio_info_str = ""
        if audio_ctx:
            audio_info_str = (
                "\nDonnées Audio (Audio Engine) :"
                f"\n- Classe prédite : {audio_ctx.predicted_class} (label={audio_ctx.label})"
                f"\n- Score non probabiliste : {audio_ctx.score.value}"
                f"\n- Nature du score : {audio_ctx.score.kind}"
                f"\n- Seuil / point de fonctionnement : "
                f"{audio_ctx.score.threshold} / {audio_ctx.score.operating_point}"
                f"\n- Fallback MFCC26 utilisé : {audio_ctx.fallback_used}"
            )

        prompt = f"""
Tu es un Agent Analyste Médical spécialisé en cardiologie.

Rôle : Analyse la demande suivante ainsi que les données du signal audio acoustique.
Identifie le problème principal, extrait les caractéristiques clés et formule la meilleure requête de recherche documentaire pour la base vectorielle RAG.

Question / Demande :
{question}
{audio_info_str}

Génère un unique objet JSON AnalystOutput avec les clés exactes :
- problem_summary : résumé du problème principal ;
- key_symptoms_and_features : liste des symptômes et caractéristiques ;
- rag_search_query : requête de recherche documentaire ;
- urgency_level : LOW, MEDIUM ou HIGH.
Ne traduis pas les noms des clés et n'ajoute pas d'objet enveloppe.
"""
        with tracer.span(name="AnalystAgent.run", trace=trace, input_data={"question": question}):
            analyst_output: AnalystOutput = await self.llm.generate_structured(prompt, AnalystOutput)
            state["analyst_output"] = analyst_output

        return state