import logging
from langgraph.graph import StateGraph, START, END

from app.config import settings
from app.graph.state import AgentState
from app.agents.audio_agent import AudioAgent
from app.agents.analyst import AnalystAgent
from app.agents.cardiologist import CardiologistAgent
from app.agents.auditor import AuditorAgent

logger = logging.getLogger("agent-orchestrator.workflow")


def should_continue(state: AgentState) -> str:
    """Routing function evaluating auditor validation and max retry bounds."""
    approved = state.get("approved", False)
    retries = state.get("retry_count", 0)

    if approved:
        logger.info("Auditor approved the medical analysis. Transitioning to END.")
        return END

    if retries >= settings.max_retries:
        logger.warning(f"Max retries limit ({settings.max_retries}) reached. Terminating workflow to END.")
        return END

    logger.info(f"Auditor requested revision (attempt {retries}/{settings.max_retries}). Routing back to cardiologist.")
    return "cardiologist"


def route_after_cardiologist(state: AgentState) -> str:
    if state.get("rag_abstained", False):
        return END
    return "auditor"


def build_graph(
    audio_agent: AudioAgent,
    analyst: AnalystAgent,
    cardiologist: CardiologistAgent,
    auditor: AuditorAgent
):
    """Builds and compiles the multi-agent LangGraph workflow."""
    workflow = StateGraph(AgentState)

    # Register agent nodes
    async def run_audio_agent(state: AgentState) -> AgentState:
        audio_file = state.get("audio_file")
        update = {
            "audio_file": None,
            "audio_filename": None,
            "audio_content_type": None,
        }
        if audio_file is None:
            return update

        filename = state.get("audio_filename")
        if not filename:
            raise ValueError("Audio filename is required when an audio file is provided")

        audio_context = await audio_agent.run(
            audio_file=audio_file,
            filename=filename,
            content_type=state.get("audio_content_type"),
        )
        return {**update, "audio_context": audio_context}

    workflow.add_node("audio_agent", run_audio_agent)
    workflow.add_node("analyst", analyst.run)
    workflow.add_node("cardiologist", cardiologist.run)
    workflow.add_node("auditor", auditor.run)

    # Workflow linear edges
    workflow.add_edge(START, "audio_agent")
    workflow.add_edge("audio_agent", "analyst")
    workflow.add_edge("analyst", "cardiologist")
    workflow.add_conditional_edges(
        "cardiologist",
        route_after_cardiologist,
        {
            "auditor": "auditor",
            END: END,
        },
    )

    # Conditional feedback loop from Auditor
    workflow.add_conditional_edges(
        "auditor",
        should_continue,
        {
            "cardiologist": "cardiologist",
            END: END
        }
    )

    return workflow.compile()