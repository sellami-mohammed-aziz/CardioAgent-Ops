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
                f"\nDonnées Audio (Service 3) :"
                f"\n- Classe prédite : {audio_ctx.predicted_class}"
                f"\n- Probabilités : {audio_ctx.probabilities}"
                f"\n- Modèle ONNX : {audio_ctx.best_model}"
            )

        prompt = f"""
Tu es un Agent Analyste Médical spécialisé en cardiologie.

Rôle : Analyse la demande suivante ainsi que les données du signal audio acoustique.
Identifie le problème principal, extrait les caractéristiques clés et formule la meilleure requête de recherche documentaire pour la base vectorielle RAG.

Question / Demande :
{question}
{audio_info_str}

Génère une réponse structurée au format AnalystOutput.
"""
        with tracer.span(name="AnalystAgent.run", trace=trace, input_data={"question": question}):
            analyst_output: AnalystOutput = await self.llm.generate_structured(prompt, AnalystOutput)
            state["analyst_output"] = analyst_output

        return state