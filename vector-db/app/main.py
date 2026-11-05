import logging
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from app.config import settings
from app.vector_store import VectorStoreManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vector-db.main")

app = FastAPI(
    title=settings.app_name,
    description="Microservice Base Vectorielle (Qdrant) pour la recherche de directives cliniques ESC via RAG",
    version="1.0.0"
)

# Singleton vector store manager instance
vector_store = VectorStoreManager()


class SearchQuery(BaseModel):
    query: str = Field(..., json_schema_extra={"example": "souffle holosystolique apexien"})
    top_k: int = Field(default=5, ge=1, le=20)


class DocumentItem(BaseModel):
    id: Optional[str] = None
    title: str
    content: str
    source: Optional[str] = "Société Européenne de Cardiologie (ESC)"
    category: Optional[str] = "Général"
    keywords: Optional[List[str]] = []


class IngestRequest(BaseModel):
    documents: List[DocumentItem]


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    count = vector_store.get_vector_count()
    return {
        "status": "healthy",
        "service": settings.app_name,
        "engine": "Qdrant Vector DB",
        "collection": settings.collection_name,
        "indexed_vectors_count": count
    }


@app.post("/search")
def search_documents(payload: SearchQuery):
    try:
        logger.info(f"Vector search request: '{payload.query}' (top_k={payload.top_k})")
        documents = vector_store.search_similarity(query=payload.query, top_k=payload.top_k)
        return {
            "query": payload.query,
            "count": len(documents),
            "documents": documents
        }
    except Exception as e:
        logger.error(f"Error executing vector search: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector search failed: {str(e)}"
        )


@app.post("/ingest", status_code=status.HTTP_201_CREATED)
def ingest_documents(payload: IngestRequest):
    try:
        docs_dict = [doc.model_dump() for doc in payload.documents]
        added_count = vector_store.add_documents(docs_dict)
        return {
            "message": f"Successfully ingested {added_count} documents into Qdrant collection.",
            "total_vectors": vector_store.get_vector_count()
        }
    except Exception as e:
        logger.error(f"Error ingesting documents: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}"
        )


@app.get("/documents")
def list_documents():
    docs = vector_store.get_all_documents()
    return {
        "total": len(docs),
        "documents": docs
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
