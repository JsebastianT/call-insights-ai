"""Load transcripts, enrich each call, embed it and store it.

Usage:
  python -m call_insights.pipeline --enricher llm --embedder fastembed --store pgvector
  python -m call_insights.pipeline --enricher keyword --embedder hashing --store memory
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from call_insights.embeddings import Embedder, get_embedder
from call_insights.enrich import Enricher, get_enricher
from call_insights.schema import Call
from call_insights.store import MemoryStore, PgVectorStore

logger = logging.getLogger(__name__)


def load_calls(path: Path) -> list[Call]:
    with path.open(encoding="utf-8") as f:
        return [Call.model_validate(json.loads(line)) for line in f if line.strip()]


def embedding_text(call: Call, summary: str) -> str:
    """What gets embedded: the customer's own words plus the summary."""
    return f"{call.customer_text()} {summary}"


def run(calls: list[Call], enricher: Enricher, embedder: Embedder, store, batch: int = 64) -> int:
    for start in range(0, len(calls), batch):
        chunk = calls[start : start + batch]
        insights = [enricher.enrich(c) for c in chunk]
        vectors = embedder.embed(
            [embedding_text(c, i.summary) for c, i in zip(chunk, insights, strict=True)]
        )
        for call, insight, vector in zip(chunk, insights, vectors, strict=True):
            store.upsert(call, insight, vector)
        logger.info("Processed %d/%d calls", min(start + batch, len(calls)), len(calls))
    return len(calls)


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich and index call transcripts")
    parser.add_argument("--input", type=Path, default=Path("data/transcripts.jsonl"))
    parser.add_argument("--enricher", choices=["llm", "keyword"], default="llm")
    parser.add_argument("--embedder", choices=["fastembed", "hashing"], default="fastembed")
    parser.add_argument("--store", choices=["pgvector", "memory"], default="pgvector")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    store = PgVectorStore() if args.store == "pgvector" else MemoryStore()
    count = run(
        load_calls(args.input), get_enricher(args.enricher), get_embedder(args.embedder), store
    )
    print(json.dumps(store.insights(), indent=2))
    logger.info("Indexed %d calls", count)


if __name__ == "__main__":
    main()
