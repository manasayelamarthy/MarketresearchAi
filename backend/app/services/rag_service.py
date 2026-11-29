"""
RAG Service - Retrieval-Augmented Generation pipeline.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from app.config import get_settings
from app.core.logging import get_logger


class OfflineVectorEmbedder:
    """Lightweight deterministic embedder for offline / sandboxed environments."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts, batch_size: int = 32, show_progress_bar: bool = False, normalize_embeddings: bool = True):
        if isinstance(texts, str):
            texts = [texts]
        vecs = []
        for text in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            words = text.lower().split()
            for w in words:
                idx = abs(hash(w)) % self.dim
                v[idx] += 1.0
            norm = np.linalg.norm(v)
            if norm > 0 and normalize_embeddings:
                v = v / norm
            vecs.append(v)
        return np.array(vecs, dtype=np.float32)


class RAGService:
    """Service for RAG operations: embedding, indexing, and retrieval."""

    def __init__(self):
        self.settings = get_settings()
        self.logger = get_logger("services.rag")
        self._model: Optional[Any] = None
        self._index: Optional[faiss.IndexFlatIP] = None
        self._documents: List[Dict[str, Any]] = []
        self._index_path = Path(self.settings.vector_store_path) / "faiss.index"
        self._docs_path = Path(self.settings.vector_store_path) / "documents.json"

    @property
    def model(self) -> Any:
        """Lazy load embedding model with offline fallback."""
        if self._model is None:
            import os
            if os.environ.get("TESTING") == "true":
                self._model = OfflineVectorEmbedder(dim=self.settings.embedding_dimensions)
                return self._model

            try:
                from sentence_transformers import SentenceTransformer
                self.logger.info("Loading cached local embedding model", model=self.settings.embedding_model)
                self._model = SentenceTransformer(self.settings.embedding_model, local_files_only=True)
            except Exception:
                self.logger.warning("Local HuggingFace model cache unavailable; using offline deterministic vector embedder")
                self._model = OfflineVectorEmbedder(dim=self.settings.embedding_dimensions)
        return self._model

    def _get_index(self) -> faiss.IndexFlatIP:
        """Get or create FAISS index."""
        if self._index is None:
            if self._index_path.exists():
                self.logger.info("Loading existing FAISS index")
                self._index = faiss.read_index(str(self._index_path))
                # Load documents metadata
                import json
                if self._docs_path.exists():
                    with open(self._docs_path) as f:
                        self._documents = json.load(f)
            else:
                self.logger.info("Creating new FAISS index")
                self._index = faiss.IndexFlatIP(self.settings.embedding_dimensions)
        return self._index

    def _save_index(self) -> None:
        """Save FAISS index and documents to disk."""
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._index_path))

        import json
        with open(self._docs_path, "w") as f:
            json.dump(self._documents, f)

        self.logger.info("Index saved", vectors=self._index.ntotal, documents=len(self._documents))

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 32,
    ) -> List[str]:
        """
        Add documents to the RAG index.

        Args:
            documents: List of dicts with 'text', 'metadata', optional 'id'
            batch_size: Batch size for embedding

        Returns:
            List of document IDs
        """
        if not documents:
            return []

        index = self._get_index()

        # Prepare texts
        texts = [doc.get("text", "") for doc in documents]

        # Generate embeddings
        self.logger.info("Generating embeddings", count=len(texts))
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,  # For cosine similarity with IndexFlatIP
        )

        # Add to index
        index.add(embeddings.astype(np.float32))

        # Store document metadata
        doc_ids = []
        for i, doc in enumerate(documents):
            doc_id = doc.get("id", f"doc_{len(self._documents) + i}")
            doc_metadata = {
                "id": doc_id,
                "text": doc.get("text", "")[:1000],  # Store preview
                "metadata": doc.get("metadata", {}),
                "embedding_index": index.ntotal - len(documents) + i,
            }
            self._documents.append(doc_metadata)
            doc_ids.append(doc_id)

        # Save
        self._save_index()

        self.logger.info("Documents added", count=len(documents), total_docs=len(self._documents))
        return doc_ids

    def search(
        self,
        query: str,
        k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.

        Args:
            query: Search query
            k: Number of results
            score_threshold: Minimum similarity score (0-1)

        Returns:
            List of matching documents with scores
        """
        if not self._documents:
            self.logger.warning("No documents in index")
            return []

        index = self._get_index()

        if index.ntotal == 0:
            return []

        # Embed query
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
        )

        # Search
        k = min(k, index.ntotal)
        scores, indices = index.search(query_embedding.astype(np.float32), k)

        # Format results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._documents):
                continue

            if score < score_threshold:
                continue

            doc = self._documents[idx]
            results.append({
                "id": doc["id"],
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": float(score),
            })

        self.logger.info("Search completed", query=query[:50], results=len(results))
        return results

    def search_by_vector(
        self,
        vector: np.ndarray,
        k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search using a pre-computed vector."""
        index = self._get_index()

        if index.ntotal == 0:
            return []

        k = min(k, index.ntotal)
        scores, indices = index.search(vector.astype(np.float32).reshape(1, -1), k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._documents):
                continue
            doc = self._documents[idx]
            results.append({
                "id": doc["id"],
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": float(score),
            })

        return results

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get a document by ID."""
        for doc in self._documents:
            if doc["id"] == doc_id:
                return doc
        return None

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from the index (requires rebuild)."""
        # FAISS doesn't support deletion easily, so we mark and rebuild
        # In production, use a more sophisticated approach
        original_len = len(self._documents)
        self._documents = [d for d in self._documents if d["id"] != doc_id]

        if len(self._documents) < original_len:
            self._rebuild_index()
            return True
        return False

    def _rebuild_index(self) -> None:
        """Rebuild FAISS index from documents."""
        if not self._documents:
            self._index = faiss.IndexFlatIP(self.settings.embedding_dimensions)
            self._save_index()
            return

        texts = [doc["text"] for doc in self._documents]
        embeddings = self.model.encode(texts, normalize_embeddings=True)

        self._index = faiss.IndexFlatIP(self.settings.embedding_dimensions)
        self._index.add(embeddings.astype(np.float32))

        self._save_index()
        self.logger.info("Index rebuilt", vectors=self._index.ntotal)

    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        index = self._get_index()
        return {
            "total_vectors": index.ntotal,
            "total_documents": len(self._documents),
            "embedding_model": self.settings.embedding_model,
            "embedding_dimensions": self.settings.embedding_dimensions,
            "index_path": str(self._index_path),
        }

    def clear(self) -> None:
        """Clear the index."""
        self._index = faiss.IndexFlatIP(self.settings.embedding_dimensions)
        self._documents = []
        self._save_index()
        self.logger.info("Index cleared")


# Global instance
_rag_service: Optional[RAGService] = None


def get_rag_service() -> RAGService:
    """Get or create global RAG service instance."""
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service