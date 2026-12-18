"""Qdrant-backed semantic memory: dataset schema + verified query history."""
from __future__ import annotations

import uuid
from typing import Any, Optional

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.embeddings import Embedder, build_embedder


def _point_id(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


class QdrantStore:
    """Two collections (`<prefix>_schema_<dim>`, `<prefix>_queries_<dim>`) behind one small API."""

    def __init__(self, settings: Settings, embedder: Optional[Embedder] = None) -> None:
        warnings: list[str] = []
        if embedder is None:
            embedder, emb_warning = build_embedder(settings.embedding_provider, settings.embedding_model)
            if emb_warning:
                warnings.append(emb_warning)
        self.embedder = embedder
        self.mode = "in-memory"
        self.client = QdrantClient(":memory:")
        if settings.qdrant_url:
            try:
                remote = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=10)
                remote.get_collections()  # fail fast if unreachable
                self.client, self.mode = remote, "remote"
            except Exception as exc:  # fall back so the app stays usable
                warnings.append(
                    f"Could not reach Qdrant at {settings.qdrant_url} ({exc}). Using in-memory Qdrant instead. "
                    "Check QDRANT_URL, port and http/https."
                )
        self.warning = " ".join(warnings)
        self.schema_collection = f"{settings.qdrant_prefix}_schema_{embedder.dim}"
        self.query_collection = f"{settings.qdrant_prefix}_queries_{embedder.dim}"
        for name in (self.schema_collection, self.query_collection):
            self._ensure(name)

    def _ensure(self, name: str) -> None:
        if not self.client.collection_exists(name):
            self.client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE),
            )

    @staticmethod
    def _dataset_filter(dataset_id: str) -> models.Filter:
        return models.Filter(
            must=[models.FieldCondition(key="dataset_id", match=models.MatchValue(value=dataset_id))]
        )

    def _search(self, collection: str, dataset_id: str, text: str, k: int, min_score: float) -> list[dict[str, Any]]:
        res = self.client.query_points(
            collection_name=collection,
            query=self.embedder.embed([text])[0],
            query_filter=self._dataset_filter(dataset_id),
            limit=k,
            with_payload=True,
        )
        return [{**(p.payload or {}), "score": round(float(p.score), 3)} for p in res.points if p.score >= min_score]

    # ---- schema memory ---------------------------------------------------
    def index_schema(self, dataset_id: str, docs: list[dict[str, Any]]) -> int:
        """Upsert one point per schema document (idempotent)."""
        if not docs:
            return 0
        vectors = self.embedder.embed([d["text"] for d in docs])
        points = [
            models.PointStruct(
                id=_point_id(f"{dataset_id}:{doc['key']}"),
                vector=vec,
                payload={"dataset_id": dataset_id, **doc},
            )
            for doc, vec in zip(docs, vectors)
        ]
        self.client.upsert(collection_name=self.schema_collection, points=points)
        return len(points)

    def search_schema(self, dataset_id: str, question: str, k: int = 8) -> list[dict[str, Any]]:
        return self._search(self.schema_collection, dataset_id, question, k, min_score=-1.0)

    # ---- verified query memory ------------------------------------------
    def remember_query(self, dataset_id: str, question: str, code: str, language: str, summary: str) -> None:
        """Store a critic-approved question/code pair for future retrieval."""
        self.client.upsert(
            collection_name=self.query_collection,
            points=[
                models.PointStruct(
                    id=_point_id(f"{dataset_id}:{question.strip().lower()}"),
                    vector=self.embedder.embed([question])[0],
                    payload={
                        "dataset_id": dataset_id,
                        "question": question,
                        "code": code,
                        "language": language,
                        "summary": summary,
                    },
                )
            ],
        )

    def search_queries(self, dataset_id: str, question: str, k: int = 2, min_score: Optional[float] = None) -> list[dict[str, Any]]:
        threshold = self.embedder.query_threshold if min_score is None else min_score
        return self._search(self.query_collection, dataset_id, question, k, threshold)
