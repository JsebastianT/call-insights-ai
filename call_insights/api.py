"""Search API: find calls by meaning and get aggregate insights.

Run: uvicorn call_insights.api:app --reload
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from call_insights.embeddings import get_embedder
from call_insights.store import PgVectorStore

app = FastAPI(title="Call Insights API", version="1.0.0")


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, examples=["customer billed two times for one purchase"])
    k: int = Field(default=5, ge=1, le=50)


@lru_cache
def get_store():
    return PgVectorStore()


@lru_cache
def get_query_embedder():
    return get_embedder(os.getenv("EMBEDDER", "fastembed"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/search")
def search(request: SearchRequest) -> dict:
    vector = get_query_embedder().embed([request.query])[0]
    hits = get_store().search(vector, request.k)
    return {"query": request.query, "results": [h.__dict__ for h in hits]}


@app.get("/insights")
def insights() -> dict:
    return get_store().insights()
