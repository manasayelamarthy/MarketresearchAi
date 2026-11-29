"""
RAG API endpoints.
"""
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field

from app.services.rag_service import get_rag_service, RAGService
from app.core.exceptions import NotFoundError, ValidationError


router = APIRouter()


# Request/Response models
class DocumentAddRequest(BaseModel):
    """Request to add documents to RAG index."""
    documents: List[dict] = Field(..., min_length=1, max_length=100)
    # Each document: {"text": "...", "metadata": {}, "id": "optional"}


class DocumentSearchRequest(BaseModel):
    """Request to search documents."""
    query: str = Field(..., min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=50)
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)


class DocumentSearchResponse(BaseModel):
    """Search result."""
    id: str
    text: str
    metadata: dict
    score: float


class DocumentAddResponse(BaseModel):
    """Response for document addition."""
    added_count: int
    document_ids: List[str]


@router.post(
    "/documents",
    response_model=DocumentAddResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add documents to RAG index",
)
async def add_documents(
    request: DocumentAddRequest,
    rag_service: RAGService = Depends(get_rag_service),
):
    """Add documents to the RAG index for retrieval."""
    doc_ids = rag_service.add_documents(request.documents)
    return DocumentAddResponse(
        added_count=len(doc_ids),
        document_ids=doc_ids,
    )


def _chunk_content(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """Split long text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def _extract_text(filename: str, raw_bytes: bytes) -> str:
    """Extract clean text from various file formats."""
    lower_name = filename.lower()
    if lower_name.endswith((".txt", ".md", ".json", ".csv", ".tsv")):
        return raw_bytes.decode("utf-8", errors="ignore")
    elif lower_name.endswith(".pdf"):
        # Graceful PDF text extraction: extract ascii and unicode text streams
        import re
        text_parts = re.findall(rb"\(([^\(\)]*)\)\s*Tj", raw_bytes)
        if text_parts:
            return b" ".join(text_parts).decode("latin-1", errors="ignore")
        return raw_bytes.decode("utf-8", errors="ignore")
    else:
        return raw_bytes.decode("utf-8", errors="ignore")


@router.post(
    "/documents/upload",
    response_model=DocumentAddResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index document files",
)
async def upload_documents(
    files: List[UploadFile] = File(...),
    rag_service: RAGService = Depends(get_rag_service),
):
    """Upload text, markdown, CSV, or document files and add chunks to the RAG index."""
    documents = []

    for file in files:
        content = await file.read()
        extracted_text = _extract_text(file.filename or "unknown", content)
        chunks = _chunk_content(extracted_text)

        for i, chunk in enumerate(chunks):
            documents.append({
                "text": chunk,
                "metadata": {
                    "filename": file.filename,
                    "content_type": file.content_type,
                    "size": len(content),
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                },
                "id": f"{file.filename}_part_{i+1}",
            })

    doc_ids = rag_service.add_documents(documents)
    return DocumentAddResponse(
        added_count=len(doc_ids),
        document_ids=doc_ids,
    )


@router.post(
    "/search",
    response_model=List[DocumentSearchResponse],
    summary="Search documents in RAG index",
)
async def search_documents(
    request: DocumentSearchRequest,
    rag_service: RAGService = Depends(get_rag_service),
):
    """Search for relevant documents using semantic similarity."""
    results = rag_service.search(
        query=request.query,
        k=request.k,
        score_threshold=request.score_threshold,
    )
    return [DocumentSearchResponse(**r) for r in results]


@router.get(
    "/documents/{doc_id}",
    response_model=dict,
    summary="Get a document by ID",
)
async def get_document(
    doc_id: str,
    rag_service: RAGService = Depends(get_rag_service),
):
    """Get a specific document from the index."""
    doc = rag_service.get_document(doc_id)
    if not doc:
        raise NotFoundError("Document not found", resource="document", resource_id=doc_id)
    return doc


@router.delete(
    "/documents/{doc_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document from RAG index",
)
async def delete_document(
    doc_id: str,
    rag_service: RAGService = Depends(get_rag_service),
):
    """Delete a document from the RAG index."""
    success = rag_service.delete_document(doc_id)
    if not success:
        raise NotFoundError("Document not found", resource="document", resource_id=doc_id)


@router.get(
    "/stats",
    summary="Get RAG index statistics",
)
async def get_rag_stats(
    rag_service: RAGService = Depends(get_rag_service),
):
    """Get statistics about the RAG index."""
    return rag_service.get_stats()


@router.post(
    "/clear",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Clear the RAG index",
)
async def clear_rag_index(
    rag_service: RAGService = Depends(get_rag_service),
):
    """Clear all documents from the RAG index."""
    rag_service.clear()