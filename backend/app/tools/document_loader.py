"""
Document Loader Tool - Loads and processes documents for research.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import get_settings
from app.core.logging import get_logger


class DocumentLoaderTool:
    """Tool for loading and searching documents."""

    def __init__(self, docs_path: Optional[str] = None):
        self.settings = get_settings()
        self.docs_path = Path(docs_path or self.settings.vector_store_path) / "documents"
        self.docs_path.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger("tools.document_loader")
        self._index: Dict[str, Any] = {}

    async def add_document(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Add a document to the index."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        # Read document content
        content = path.read_text(encoding="utf-8", errors="ignore")

        # Simple chunking (in production, use proper text splitting)
        chunks = self._chunk_text(content, chunk_size=1000, overlap=200)

        doc_id = path.stem
        self._index[doc_id] = {
            "id": doc_id,
            "title": path.name,
            "path": str(path),
            "content": content,
            "chunks": chunks,
            "metadata": metadata or {},
        }

        self.logger.info("Document added", doc_id=doc_id, chunks=len(chunks))
        return {"id": doc_id, "chunks": len(chunks)}

    async def search(
        self,
        query: str,
        max_results: int = 10,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Search indexed documents, querying RAG vector store first if available."""
        results = []

        # 1. Query RAG vector store first
        try:
            from app.services.rag_service import get_rag_service
            rag = get_rag_service()
            rag_docs = rag.search(query=query, k=max_results)
            for r in rag_docs:
                results.append({
                    "title": r.get("metadata", {}).get("filename", r.get("id", "RAG Document")),
                    "path": r.get("metadata", {}).get("filename", r.get("id", "")),
                    "snippet": r.get("text", "")[:600],
                    "score": r.get("score", 0.8),
                    "metadata": r.get("metadata", {}),
                    "source": "rag_vector_store",
                })
        except Exception as e:
            self.logger.warning("RAG vector search failed, using local document index", error=str(e))

        # 2. Search local memory documents
        if self._index:
            query_terms = query.lower().split()
            for doc_id, doc in self._index.items():
                score = 0
                matched_chunks = []
                for i, chunk in enumerate(doc["chunks"]):
                    chunk_lower = chunk.lower()
                    chunk_score = sum(1 for term in query_terms if term in chunk_lower)
                    if chunk_score > 0:
                        matched_chunks.append({
                            "chunk_index": i,
                            "text": chunk[:500],
                            "score": chunk_score,
                        })
                        score += chunk_score

                if score > 0:
                    results.append({
                        "title": doc["title"],
                        "path": doc["path"],
                        "snippet": matched_chunks[0]["text"] if matched_chunks else "",
                        "score": score,
                        "matched_chunks": matched_chunks[:3],
                        "metadata": doc["metadata"],
                        "source": "local_document",
                    })

        # Sort by score descending
        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        self.logger.info("Document search completed", query=query, results=len(results))
        return results[:max_results]

    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks."""
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            start += chunk_size - overlap

        return chunks

    def list_documents(self) -> List[Dict[str, Any]]:
        """List all indexed documents."""
        return [
            {
                "id": doc_id,
                "title": doc["title"],
                "chunks": len(doc["chunks"]),
                "metadata": doc["metadata"],
            }
            for doc_id, doc in self._index.items()
        ]

    def remove_document(self, doc_id: str) -> bool:
        """Remove a document from the index."""
        if doc_id in self._index:
            del self._index[doc_id]
            self.logger.info("Document removed", doc_id=doc_id)
            return True
        return False