"""
Node helper wrappers and state utility functions for agent orchestrator graph.
"""

from typing import BinaryIO

from app.graph.state import AgentState


def create_initial_state(
    question: str,
    audio_context=None,
    audio_file: BinaryIO | None = None,
    audio_filename: str | None = None,
    audio_content_type: str | None = None,
) -> AgentState:
    """Build request state; audio_file is transient and cleared by AudioAgent."""
    return {
        "question": question,
        "audio_context": audio_context,
        "audio_file": audio_file,
        "audio_filename": audio_filename,
        "audio_content_type": audio_content_type,
        "analyst_output": None,
        "retrieved_documents": [],
        "rag_abstained": False,
        "rag_decision": None,
        "cardiologist_output": None,
        "audit_output": None,
        "approved": False,
        "retry_count": 0,
        "audit_feedback": None,
        "errors": []
    }
