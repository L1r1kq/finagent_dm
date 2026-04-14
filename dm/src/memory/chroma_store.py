from __future__ import annotations

import os
import chromadb
from chromadb.config import Settings as ChromaSettings
from datetime import datetime
from typing import Any

from src.config import settings

_CHROMA_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", ".chroma_data")


class _HashEmbeddingFunction(chromadb.EmbeddingFunction):
    """Lightweight offline embedding function based on character n-gram hashing.

    Not as accurate as transformer-based embeddings, but requires zero network
    access and no extra downloads — suitable for local dev and RAG over small
    corpora (thousands of documents).
    """

    DIM = 384

    def name(self) -> str:
        return "hash_embedding"

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        import hashlib
        import math

        embeddings: list[list[float]] = []
        for text in input:
            vec = [0.0] * self.DIM
            # Sliding window of 3-grams → deterministic hash → accumulate
            tokens = text.lower().split()
            for i, token in enumerate(tokens):
                for ng_size in (1, 2, 3):
                    ng = " ".join(tokens[i: i + ng_size])
                    h = int(hashlib.md5(ng.encode()).hexdigest(), 16)
                    idx = h % self.DIM
                    # Use position-weighted contribution
                    vec[idx] += 1.0 / (1 + i)
            # L2 normalise
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            embeddings.append([v / norm for v in vec])
        return embeddings


def _make_client() -> chromadb.ClientAPI:
    """Return an HTTP client if ChromaDB server is reachable, else PersistentClient."""
    try:
        import httpx
        httpx.get(
            f"http://{settings.CHROMA_HOST}:{settings.CHROMA_PORT}/api/v2/heartbeat",
            timeout=2,
        )
        return chromadb.HttpClient(
            host=settings.CHROMA_HOST,
            port=settings.CHROMA_PORT,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    except Exception:
        os.makedirs(_CHROMA_DATA_DIR, exist_ok=True)
        return chromadb.PersistentClient(
            path=_CHROMA_DATA_DIR,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                # Disable automatic model download — use hash-based embeddings
                chroma_server_authn_provider=None,
            ),
        )


class ChromaMemory:
    """Long-term RAG memory backed by ChromaDB.

    Stores analysis results and financial documents so the system can
    retrieve past analyses when answering follow-up questions.
    Uses HTTP client when a ChromaDB server is available, falls back to
    PersistentClient (local disk) for standalone/development usage.
    """

    def __init__(self) -> None:
        self._client = _make_client()
        self._collection = self._client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION,
            embedding_function=_HashEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )

    def store_analysis(
        self,
        ticker: str,
        analysis_type: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Persist an analysis result in the vector store.

        Returns the generated document id.
        """
        doc_id = f"{ticker}_{analysis_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        doc_metadata: dict[str, Any] = {
            "ticker": ticker.upper(),
            "analysis_type": analysis_type,
            "created_at": datetime.now().isoformat(),
        }
        if metadata:
            doc_metadata.update(metadata)

        self._collection.add(
            documents=[content],
            metadatas=[doc_metadata],
            ids=[doc_id],
        )
        return doc_id

    def search(
        self,
        query: str,
        n_results: int = 5,
        ticker: str | None = None,
    ) -> list[dict]:
        """Semantic search over stored analyses.

        Optionally filter by ticker symbol.
        """
        where_filter = {"ticker": ticker.upper()} if ticker else None

        results = self._collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter,
        )

        docs: list[dict] = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                distance = results["distances"][0][i] if results["distances"] else None
                docs.append({
                    "content": doc,
                    "metadata": meta,
                    "relevance_score": 1 - distance if distance is not None else None,
                })
        return docs

    def get_ticker_history(self, ticker: str, limit: int = 10) -> list[dict]:
        """Retrieve all past analyses for a given ticker."""
        results = self._collection.get(
            where={"ticker": ticker.upper()},
            limit=limit,
        )

        docs: list[dict] = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"]):
                docs.append({
                    "content": doc,
                    "metadata": results["metadatas"][i] if results["metadatas"] else {},
                })
        return docs

    def clear(self) -> None:
        """Delete all documents from the collection (for testing)."""
        self._client.delete_collection(settings.CHROMA_COLLECTION)
        self._collection = self._client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )


def get_chroma_memory() -> ChromaMemory:
    """Factory that returns a singleton-like ChromaMemory instance."""
    return ChromaMemory()
