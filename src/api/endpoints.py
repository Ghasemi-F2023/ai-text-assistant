"""
FastAPI endpoints for the Persian RAG system.
"""

import time
import sys
import os
import sqlite3
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import faiss

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/endpoints.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Data models
class SearchQuery(BaseModel):
    query: str
    top_k: Optional[int] = 10
    category: Optional[str] = None

class Document(BaseModel):
    id: int
    title: str
    content: str
    category: str
    similarity: Optional[float] = None

class SearchResponse(BaseModel):
    query: str
    results: List[Document]
    total_results: int
    processing_time_ms: float

class HealthResponse(BaseModel):
    status: str
    version: str
    dependencies: Dict[str, str]

class IngestRequest(BaseModel):
    title: str
    content: str
    category: Optional[str] = "general"
    metadata: Optional[Dict[str, Any]] = None

# FastAPI app instance
app = FastAPI(
    title="Persian RAG System",
    description="Retrieval-Augmented Generation system for Persian documents",
    version="1.0.0",
    contact={
        "name": "Development Team",
        "email": "dev@example.com"
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT"
    }
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# System status variables
system_status = {
    "initialized": False,
    "vector_store_ready": False,
    "embedding_model_ready": False
}

@app.on_event("startup")
async def startup_event():
    """Event triggered on application startup."""
    logger.info("🚀 RAG system is starting...")

    try:
        # Here we will later initialize models and database
        system_status["initialized"] = True
        logger.info("✅ RAG system started successfully.")
    except Exception as e:
        logger.error(f"❌ Error starting system: {e}")
        system_status["initialized"] = False

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Welcome to the Persian RAG system",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_check": "/api/health"
    }

@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    dependencies = {
        "python": sys.version.split()[0],
        "sqlite": sqlite3.sqlite_version,
        "faiss": faiss.__version__ if hasattr(faiss, '__version__') else "unknown"
    }

    try:
        # Test SQLite connection
        conn = sqlite3.connect("./data/rag_database.db")
        conn.close()
        dependencies["sqlite_status"] = "connected"
    except:
        dependencies["sqlite_status"] = "error"

    return HealthResponse(
        status="healthy" if system_status["initialized"] else "degraded",
        version="1.0.0",
        dependencies=dependencies
    )

@app.post("/api/search", response_model=SearchResponse, tags=["Search"])
async def search_documents(search_query: SearchQuery):
    """
    Intelligent search over documents.
    """
    start_time = time.time()

    # Placeholder: actual search logic will be implemented later
    # For now, return sample data
    sample_documents = [
        {
            "id": 1,
            "title": "قانون مالیات مستقیم",
            "content": "قانون مالیات‌های مستقیم مصوب سال ۱۳۹۴...",
            "category": "قانون",
            "similarity": 0.95
        },
        {
            "id": 2,
            "title": "آیین‌نامه دورکاری",
            "content": "شرایط و ضوابط دورکاری کارمندان...",
            "category": "آیین‌نامه",
            "similarity": 0.87
        }
    ]

    # Filter by category if provided
    if search_query.category:
        filtered_docs = [
            doc for doc in sample_documents
            if doc["category"] == search_query.category
        ]
    else:
        filtered_docs = sample_documents

    # Limit results
    results = filtered_docs[:search_query.top_k]

    processing_time = (time.time() - start_time) * 1000  # milliseconds

    return SearchResponse(
        query=search_query.query,
        results=[Document(**doc) for doc in results],
        total_results=len(results),
        processing_time_ms=processing_time
    )

@app.post("/api/ingest", tags=["Ingestion"])
async def ingest_document(document: IngestRequest):
    """
    Ingest a new document into the system.
    """
    # Placeholder: storage logic will be implemented later
    return {
        "message": "Document received (storage temporarily disabled)",
        "document_id": 999,
        "title": document.title,
        "category": document.category
    }

@app.get("/api/stats", tags=["Statistics"])
async def get_statistics():
    """Get system statistics."""
    data_dir = Path("./data")
    db_file = data_dir / "rag_database.db"

    stats = {
        "system_status": system_status,
        "database": {
            "exists": db_file.exists(),
            "size_bytes": db_file.stat().st_size if db_file.exists() else 0
        },
        "vector_store": {
            "initialized": system_status["vector_store_ready"]
        },
        "directories": {
            "data": str(data_dir.absolute()),
            "embeddings": str((data_dir / "embeddings").absolute())
        }
    }

    return stats

@app.get("/api/categories", tags=["Metadata"])
async def get_categories():
    """Get list of available categories."""
    categories = [
        "قانون",
        "آیین‌نامه",
        "دستورالعمل",
        "بخشنامه",
        "گزارش",
        "مقاله",
        "تجاری",
        "اداری",
        "مالی",
        "فنی"
    ]

    return {"categories": categories}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "endpoints:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )