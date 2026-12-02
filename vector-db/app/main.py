import logging
from functools import lru_cache
from typing import Any, Dict, List, Optional
from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from app.config import settings
from app.initialize_qdrant import index_documents
from app.vector_store import VectorStoreManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vector-db.main")

app = FastAPI(
    title=settings.app_name,
    description="Microservice Base Vectorielle (Qdrant) pour la recherche de directives cliniques ESC via RAG",
    version="1.0.0"
)

@lru_cache
def get_vector_store() -> VectorStoreManager:
    return VectorStoreManager()


class SearchQuery(BaseModel):
    query: str = Field(..., json_schema_extra={"example": "souffle holosystolique apexien"})
    top_k: int = Field(default=5, ge=1, le=20)


class DocumentItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: Optional[str] = None
    title: str
    content: str
    source: Optional[str] = "Société Européenne de Cardiologie (ESC)"
    category: Optional[str] = "Général"
    keywords: Optional[List[str]] = []


class IngestRequest(BaseModel):
    documents: List[DocumentItem]


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check(vector_store: VectorStoreManager = Depends(get_vector_store)):
    count = vector_store.get_vector_count()
    return {
        "status": "healthy",
        "service": settings.app_name,
        "engine": "Qdrant Vector DB",
        "collection": settings.collection_name,
        "indexed_vectors_count": count
    }


@app.post("/search")
def search_documents(
    payload: SearchQuery,
    vector_store: VectorStoreManager = Depends(get_vector_store),
):
    try:
        logger.info(f"Vector search request: '{payload.query}' (top_k={payload.top_k})")
        documents = vector_store.search_similarity(query=payload.query, top_k=payload.top_k)
        return {
            "query": payload.query,
            "count": len(documents),
            "documents": documents
        }
    except Exception as e:
        logger.exception("Error executing vector search")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector search failed: {str(e)}"
        )


@app.post("/ingest", status_code=status.HTTP_201_CREATED)
def ingest_documents(
    payload: IngestRequest,
    vector_store: VectorStoreManager = Depends(get_vector_store),
):
    try:
        docs_dict: List[Dict[str, Any]] = [
            doc.model_dump(exclude_unset=True) for doc in payload.documents
        ]
        result = index_documents(docs_dict, vector_store=vector_store)
        return {
            "message": (
                f"Successfully ingested {result['chunks']} chunks from "
                f"{result['source_documents']} documents into Qdrant collection."
            ),
            "source_documents": result["source_documents"],
            "chunks": result["chunks"],
            "total_vectors": vector_store.get_vector_count(),
        }
    except Exception as e:
        logger.exception("Error ingesting documents")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}"
        )


@app.get("/documents")
def list_documents(vector_store: VectorStoreManager = Depends(get_vector_store)):
    docs = vector_store.get_all_documents()
    return {
        "total": len(docs),
        "documents": docs
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
