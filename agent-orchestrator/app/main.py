import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.schemas.models import UserRequest, OrchestrationResponse
from app.clients.llm_client import LLMClient
from app.clients.vector_db_client import VectorDBClient
from app.agents.analyst import AnalystAgent
from app.agents.cardiologist import CardiologistAgent
from app.agents.auditor import AuditorAgent
from app.graph.workflow import build_graph
from app.graph.nodes import create_initial_state
from app.tracing import tracer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agent-orchestrator.main")

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Microservice 4: Agent Orchestrator Multi-Agents (LangGraph, RAG, Langfuse Tracing & Pydantic Guardrails)"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instantiate Clients
llm_client = LLMClient(settings.llm_server_url)
vector_db_client = VectorDBClient(settings.vector_db_url)

# Instantiate Agents
analyst_agent = AnalystAgent(llm_client)
cardiologist_agent = CardiologistAgent(llm_client, vector_db_client)
auditor_agent = AuditorAgent(llm_client)

# Compile Graph Workflow
orchestrator_graph = build_graph(
    analyst=analyst_agent,
    cardiologist=cardiologist_agent,
    auditor=auditor_agent
)


@app.get("/")
async def root():
    return {
        "service": "agent-orchestrator",
        "status": "online",
        "tracing": "Langfuse enabled" if settings.enable_tracing else "disabled",
        "docs_url": "/docs"
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "agent-orchestrator",
        "mock_mode": settings.mock_mode,
        "llm_server_url": settings.llm_server_url,
        "vector_db_url": settings.vector_db_url,
        "langfuse_tracing": settings.enable_tracing,
        "max_retries": settings.max_retries
    }


@app.post("/orchestrate", response_model=OrchestrationResponse)
async def orchestrate(request: UserRequest):
    logger.info(f"Received orchestration request: {request.question[:60]}...")
    
    # Create top-level Langfuse trace for agent graph execution
    trace = tracer.create_trace(
        name="CardioAgent-Ops Workflow Execution",
        metadata={
            "mock_mode": settings.mock_mode,
            "has_audio_context": request.audio_context is not None
        }
    )

    try:
        initial_state = create_initial_state(
            question=request.question,
            audio_context=request.audio_context
        )
        initial_state["trace"] = trace

        final_state = await orchestrator_graph.ainvoke(initial_state)

        execution_mode = "mock" if settings.mock_mode else "live"
        approved = final_state.get("approved", False)

        response = OrchestrationResponse(
            status="success" if approved else "rejected",
            question=final_state.get("question", request.question),
            audio_context=final_state.get("audio_context"),
            analyst_output=final_state.get("analyst_output"),
            cardiologist_output=final_state.get("cardiologist_output"),
            audit_output=final_state.get("audit_output"),
            approved=approved,
            total_retries=final_state.get("retry_count", 0),
            execution_mode=execution_mode
        )
        
        # Flush Langfuse traces
        tracer.flush()
        return response

    except Exception as err:
        logger.exception("Error during graph execution")
        tracer.flush()
        raise HTTPException(
            status_code=500,
            detail=f"Orchestration failure: {str(err)}"
        )