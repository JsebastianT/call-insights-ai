"""Where enriched calls and their embeddings live.

- PgVectorStore: PostgreSQL + pgvector with an HNSW index for cosine search.
- MemoryStore: same interface in memory, for tests and quick demos.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass

import numpy as np

from call_insights.embeddings import DIMENSIONS
from call_insights.schema import Call, CallInsight

DEFAULT_URL = "postgresql://insights:insights@localhost:5432/calls"


@dataclass
class SearchHit:
    call_id: str
    score: float
    intent: str
    sentiment: float
    resolution: str
    summary: str


class MemoryStore:
    def __init__(self) -> None:
        self.rows: dict[str, tuple[Call, CallInsight, np.ndarray]] = {}

    def upsert(self, call: Call, insight: CallInsight, vector: np.ndarray) -> None:
        self.rows[call.call_id] = (call, insight, vector)

    def search(self, vector: np.ndarray, k: int = 5) -> list[SearchHit]:
        scored = sorted(
            ((float(np.dot(vector, v)), c, i) for c, i, v in self.rows.values()),
            key=lambda x: x[0],
            reverse=True,
        )[:k]
        return [SearchHit(c.call_id, round(s, 4), i.intent, i.sentiment, i.resolution, i.summary)
                for s, c, i in scored]  # fmt: skip

    def insights(self) -> dict:
        items = [i for _, i, _ in self.rows.values()]
        return summarize(items)


def summarize(items: list[CallInsight]) -> dict:
    total = len(items)
    by_intent = Counter(i.intent for i in items)
    return {
        "calls": total,
        "resolved_by_bot_pct": round(
            100 * sum(i.resolution == "resolved_by_bot" for i in items) / total, 1
        ) if total else 0.0,
        "avg_sentiment": round(sum(i.sentiment for i in items) / total, 3) if total else 0.0,
        "by_intent": [
            {
                "intent": intent,
                "calls": n,
                "escalated_pct": round(100 * sum(
                    i.resolution == "escalated" for i in items if i.intent == intent) / n, 1),
                "avg_sentiment": round(
                    sum(i.sentiment for i in items if i.intent == intent) / n, 3),
            }
            for intent, n in by_intent.most_common()
        ],
    }  # fmt: skip


class PgVectorStore:
    def __init__(self, url: str | None = None) -> None:
        import psycopg2
        from pgvector.psycopg2 import register_vector

        self.conn = psycopg2.connect(url or os.getenv("DATABASE_URL", DEFAULT_URL))
        self.conn.autocommit = True
        with self.conn.cursor() as cur:
            cur.execute("create extension if not exists vector")
        register_vector(self.conn)
        with self.conn.cursor() as cur:
            cur.execute(f"""
                create table if not exists call_insights (
                    call_id     text primary key,
                    started_at  timestamp not null,
                    transcript  jsonb not null,
                    intent      text not null,
                    sentiment   real not null,
                    resolution  text not null,
                    summary     text not null,
                    pain_point  text not null,
                    embedding   vector({DIMENSIONS}) not null
                );
                create index if not exists call_insights_embedding_hnsw
                    on call_insights using hnsw (embedding vector_cosine_ops);
            """)

    def upsert(self, call: Call, insight: CallInsight, vector: np.ndarray) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                insert into call_insights values (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                on conflict (call_id) do update set
                    intent = excluded.intent, sentiment = excluded.sentiment,
                    resolution = excluded.resolution, summary = excluded.summary,
                    pain_point = excluded.pain_point, embedding = excluded.embedding
                """,
                (call.call_id, call.started_at, call.model_dump_json(include={"transcript"}),
                 insight.intent, insight.sentiment, insight.resolution, insight.summary,
                 insight.pain_point, vector),
            )  # fmt: skip

    def search(self, vector: np.ndarray, k: int = 5) -> list[SearchHit]:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                select call_id, 1 - (embedding <=> %s) as score, intent, sentiment,
                       resolution, summary
                from call_insights
                order by embedding <=> %s
                limit %s
                """,
                (vector, vector, k),
            )
            return [SearchHit(r[0], round(float(r[1]), 4), *r[2:]) for r in cur.fetchall()]

    def insights(self) -> dict:
        with self.conn.cursor() as cur:
            cur.execute(
                "select intent, sentiment, resolution, summary, pain_point from call_insights"
            )
            items = [CallInsight(intent=r[0], sentiment=r[1], resolution=r[2], summary=r[3],
                                 pain_point=r[4]) for r in cur.fetchall()]  # fmt: skip
        return summarize(items)
