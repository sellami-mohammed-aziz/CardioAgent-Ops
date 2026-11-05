"""
Node helper wrappers and state utility functions for agent orchestrator graph.
"""

from app.graph.state import AgentState

def create_initial_state(question: str, audio_context=None) -> AgentState:
    return {
        "question": question,
        "audio_context": audio_context,
        "analyst_output": None,
        "retrieved_documents": [],
        "cardiologist_output": None,
        "audit_output": None,
        "approved": False,
        "retry_count": 0,
        "audit_feedback": None,
        "errors": []
    }
