import logging
from typing import Any, BinaryIO

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from app.config import settings
from app.schemas.models import UserRequest, OrchestrationResponse
from app.schemas.audio_contract import AudioEngineResult
from app.clients.llm_client import LLMClient
from app.clients.vector_db_client import VectorDBClient
from app.clients.audio_engine_client import (
    AudioEngineClient,
    AudioEngineContractError,
    AudioEngineError,
    AudioEngineHTTPError,
    AudioEngineInvalidJSONError,
    AudioEngineRequestError,
    AudioEngineTimeoutError,
)
from app.agents.audio_agent import AudioAgent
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
audio_engine_client = AudioEngineClient()

# Instantiate Agents
analyst_agent = AnalystAgent(llm_client)
cardiologist_agent = CardiologistAgent(llm_client, vector_db_client)
auditor_agent = AuditorAgent(llm_client)
audio_agent = AudioAgent(audio_engine_client)

# Compile Graph Workflow
orchestrator_graph = build_graph(
    audio_agent=audio_agent,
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
        "audio_engine_url": settings.audio_engine_url,
        "mlflow_tracking_uri": settings.mlflow_tracking_uri,
        "langfuse_tracing": settings.enable_tracing,
        "max_retries": settings.max_retries
    }


@app.post("/analyze_pcg", response_model=AudioEngineResult)
async def analyze_pcg(audio: UploadFile = File(...)) -> AudioEngineResult:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Le fichier audio est vide")

    filename = audio.filename or "audio.wav"
    try:
        async with httpx.AsyncClient(timeout=settings.timeout_seconds) as client:
            response = await client.post(
                settings.audio_engine_url,
                files={
                    "audio": (
                        filename,
                        audio_bytes,
                        audio.content_type or "application/octet-stream",
                    )
                },
            )
    except httpx.RequestError as err:
        logger.exception("Audio Engine request failed")
        raise HTTPException(
            status_code=502,
            detail=f"Audio Engine indisponible : {err}",
        ) from err

    try:
        payload = response.json()
    except ValueError as err:
        raise HTTPException(
            status_code=502,
            detail="Réponse JSON invalide du service audio-engine",
        ) from err

    if response.status_code >= 400:
        detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
        raise HTTPException(status_code=response.status_code, detail=detail)
    try:
        return AudioEngineResult.model_validate(payload)
    except ValidationError as err:
        logger.error("Audio Engine response does not match the audio result contract")
        raise HTTPException(
            status_code=502,
            detail="Réponse du service audio-engine non conforme au contrat",
        ) from err


@app.post("/orchestrate", response_model=OrchestrationResponse)
async def orchestrate(request: UserRequest):
    return await _run_orchestration(request)


def _audio_engine_http_exception(error: AudioEngineError) -> HTTPException:
    if isinstance(error, AudioEngineHTTPError):
        return HTTPException(
            status_code=error.status_code,
            detail="Le service Audio Engine a refusé la requête",
        )
    if isinstance(error, AudioEngineTimeoutError):
        return HTTPException(
            status_code=504,
            detail="Délai dépassé lors de l'appel à l'Audio Engine",
        )
    if isinstance(
        error,
        (AudioEngineContractError, AudioEngineInvalidJSONError, AudioEngineRequestError),
    ):
        return HTTPException(
            status_code=502,
            detail="Réponse ou communication invalide avec l'Audio Engine",
        )
    return HTTPException(
        status_code=502,
        detail="Échec inattendu de l'Audio Engine",
    )


async def _run_orchestration(
    request: UserRequest,
    audio_file: BinaryIO | None = None,
    audio_filename: str | None = None,
    audio_content_type: str | None = None,
) -> OrchestrationResponse:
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
            audio_context=request.audio_context,
            audio_file=audio_file,
            audio_filename=audio_filename,
            audio_content_type=audio_content_type,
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
            rag_decision=final_state.get("rag_decision"),
            retrieved_documents=final_state.get("retrieved_documents", []),
            rag_abstained=final_state.get("rag_abstained", False),
            approved=approved,
            total_retries=final_state.get("retry_count", 0),
            execution_mode=execution_mode
        )
        
        # Flush Langfuse traces
        tracer.flush()
        return response

    except AudioEngineError as err:
        logger.warning("Audio Engine failed during graph execution: %s", err)
        tracer.flush()
        raise _audio_engine_http_exception(err) from err
    except httpx.TimeoutException as err:
        logger.exception("LLM request timed out during graph execution")
        tracer.flush()
        raise HTTPException(
            status_code=504,
            detail="Délai dépassé lors de la communication avec le modèle LLM (Ollama)",
        ) from err
    except httpx.HTTPError as err:
        logger.exception("LLM request failed during graph execution")
        tracer.flush()
        raise HTTPException(
            status_code=503,
            detail="Le service du modèle LLM (Ollama) est indisponible",
        ) from err
    except Exception as err:
        logger.exception("Error during graph execution")
        tracer.flush()
        raise HTTPException(
            status_code=500,
            detail=f"Orchestration failure: {str(err)}"
        )


@app.post("/orchestrate_with_audio", response_model=OrchestrationResponse)
async def orchestrate_with_audio(
    question: str = Form(..., min_length=3, max_length=2000),
    audio: UploadFile | None = File(default=None),
) -> OrchestrationResponse:
    try:
        try:
            request = UserRequest(question=question)
        except ValidationError as err:
            raise HTTPException(status_code=422, detail=err.errors()) from err

        if audio is not None:
            if not await audio.read(1):
                raise HTTPException(status_code=400, detail="Le fichier audio est vide")
            await audio.seek(0)
            return await _run_orchestration(
                request,
                audio_file=audio.file,
                audio_filename=audio.filename or "audio.wav",
                audio_content_type=audio.content_type,
            )

        return await _run_orchestration(request)
    finally:
        if audio is not None:
            await audio.close()