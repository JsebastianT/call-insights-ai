import numpy as np
from fastapi.testclient import TestClient

from call_insights import api, transcripts
from call_insights.embeddings import HashingEmbedder
from call_insights.enrich import KeywordEnricher
from call_insights.pipeline import run
from call_insights.store import MemoryStore


def build_store(n=200):
    store = MemoryStore()
    calls = [c for c, _ in transcripts.generate(n)]
    run(calls, KeywordEnricher(), HashingEmbedder(), store)
    return store


def test_hashing_vectors_are_normalized_and_similar_text_scores_higher():
    a, b, c = HashingEmbedder().embed(
        ["charged twice on my card", "two charges on my card", "my internet is down"]
    )
    assert np.isclose(np.linalg.norm(a), 1.0)
    assert np.dot(a, b) > np.dot(a, c)


def test_search_returns_the_closest_calls():
    store = build_store()
    query = HashingEmbedder().embed(["My internet has no connection"])[0]
    hits = store.search(query, k=5)

    assert len(hits) == 5
    assert hits[0].score >= hits[-1].score
    assert hits[0].intent == "service_outage"


def test_insights_summary():
    summary = build_store().insights()

    assert summary["calls"] == 200
    assert 0 < summary["resolved_by_bot_pct"] < 100
    assert {row["intent"] for row in summary["by_intent"]} <= set(
        i for i in KeywordEnricher.KEYWORDS
    )


def test_api_search_and_insights(monkeypatch):
    store = build_store(50)
    monkeypatch.setattr(api, "get_store", lambda: store)
    monkeypatch.setattr(api, "get_query_embedder", lambda: HashingEmbedder())
    client = TestClient(api.app)

    response = client.post("/search", json={"query": "I want to cancel my account", "k": 3})
    assert response.status_code == 200
    assert response.json()["results"][0]["intent"] == "cancellation"

    assert client.get("/insights").json()["calls"] == 50
    assert client.post("/search", json={"query": "x"}).status_code == 422
