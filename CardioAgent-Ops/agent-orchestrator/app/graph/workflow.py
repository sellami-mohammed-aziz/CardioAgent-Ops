import logging
from langgraph.graph import StateGraph, START, END

from app.config import settings
from app.graph.state import AgentState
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


def build_graph(
    analyst: AnalystAgent,
    cardiologist: CardiologistAgent,
    auditor: AuditorAgent
):
    """Builds and compiles the multi-agent LangGraph workflow."""
    workflow = StateGraph(AgentState)

    # Register agent nodes
    workflow.add_node("analyst", analyst.run)
    workflow.add_node("cardiologist", cardiologist.run)
    workflow.add_node("auditor", auditor.run)

    # Workflow linear edges
    workflow.add_edge(START, "analyst")
    workflow.add_edge("analyst", "cardiologist")
    workflow.add_edge("cardiologist", "auditor")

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