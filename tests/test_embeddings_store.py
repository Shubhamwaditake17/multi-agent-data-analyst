import math

from app.config import Settings
from app.embeddings import HashingEmbedder, build_embedder, hash_embed
from app.qdrant_store import QdrantStore


def test_hash_embed_is_deterministic_and_normalised():
    a, b = hash_embed("revenue by region"), hash_embed("revenue by region")
    assert a == b and math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-6)


def test_similar_text_scores_higher():
    dot = lambda u, v: sum(x * y for x, y in zip(u, v))  # noqa: E731
    q = hash_embed("total revenue by region")
    assert dot(q, hash_embed("revenue by region summary")) > dot(q, hash_embed("customer segment discount"))


def test_fastembed_falls_back_to_hashing(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("fastembed"):
            raise ImportError("no fastembed")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    emb, warning = build_embedder("fastembed", "any")
    assert isinstance(emb, HashingEmbedder) and "hashing" in warning.lower()


def test_schema_index_and_search(store):
    docs = [
        {"key": "sales.revenue", "table": "sales", "column": "revenue", "description": "d", "text": "column revenue numeric money"},
        {"key": "sales.region", "table": "sales", "column": "region", "description": "d", "text": "column region categorical geography"},
    ]
    assert store.index_schema("ds1", docs) == 2
    assert store.index_schema("ds1", docs) == 2  # idempotent
    hits = store.search_schema("ds1", "revenue money", k=2)
    assert hits[0]["column"] == "revenue"
    assert store.search_schema("other-dataset", "revenue", k=2) == []


def test_query_memory_roundtrip(store):
    store.remember_query("ds1", "Show revenue by region", "SELECT 1", "sql", "1 rows")
    found = store.search_queries("ds1", "show the revenue by region")
    assert found and found[0]["code"] == "SELECT 1"
    assert store.search_queries("ds1", "zebra giraffe") == []


def test_unreachable_remote_falls_back():
    s = QdrantStore(Settings(embedding_provider="hash", qdrant_url="http://127.0.0.1:1"))
    assert s.mode == "in-memory" and "Could not reach" in s.warning
