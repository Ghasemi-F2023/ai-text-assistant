"""
Pydantic models for API request/response schemas.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class DocumentBase(BaseModel):
    """Base model for a document."""
    title: str = Field(..., description="Document title")
    content: str = Field(..., description="Document content")
    category: str = Field(..., description="Document category")
    metadata: Optional[Dict[str, Any]] = Field(default={}, description="Additional metadata")


class DocumentCreate(DocumentBase):
    """Model for creating a new document."""
    pass


class DocumentResponse(DocumentBase):
    """Model for document response."""
    id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class SearchQuery(BaseModel):
    """Model for search request."""
    query: str = Field(..., description="Search query text")
    top_k: Optional[int] = Field(10, description="Number of results", ge=1, le=100)
    category: Optional[str] = Field(None, description="Category filter")
    similarity_threshold: Optional[float] = Field(0.6, description="Minimum similarity score", ge=0.0, le=1.0)


class SearchResult(BaseModel):
    """Model for a single search result."""
    document: DocumentResponse
    similarity_score: float = Field(..., description="Similarity score", ge=0.0, le=1.0)
    rank: int = Field(..., description="Result rank")


class SearchResponse(BaseModel):
    """Model for search response."""
    query: str
    results: List[SearchResult]
    total_results: int
    processing_time_ms: float


class HealthCheck(BaseModel):
    """Model for health check response."""
    status: str
    version: str
    timestamp: datetime
    dependencies: Dict[str, str]


class SystemStats(BaseModel):
    """Model for system statistics."""
    documents_count: int
    categories_count: int
    vector_store_size: int
    database_size_mb: float
    last_update: datetime


class BatchIngestRequest(BaseModel):
    """Model for batch document ingestion request."""
    documents: List[DocumentCreate]
    overwrite: Optional[bool] = Field(False, description="Overwrite existing documents")


class BatchIngestResponse(BaseModel):
    """Model for batch ingestion response."""
    total_documents: int
    successful: int
    failed: int
    failed_documents: List[Dict[str, Any]]
    processing_time_ms: float