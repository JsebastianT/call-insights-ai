"""CI check: paraphrased questions must find the right kind of call.

None of these queries reuse the exact wording in the transcripts, so a match
means the embeddings captured meaning, not just shared keywords.
"""

from __future__ import annotations

import sys
from collections import Counter

from call_insights.embeddings import get_embedder
from call_insights.store import PgVectorStore

QUERIES = {
    "I got billed two separate times for one purchase": "double_charge",
    "my bank card is being rejected at checkout": "payment_failed",
    "the delivery still has not shown up": "late_delivery",
    "I would like my money returned for a defective product": "refund_request",
    "wifi stopped working at my house": "service_outage",
    "I want a bigger data package": "plan_upgrade",
    "I am leaving your company and ending my contract": "cancellation",
}


def main() -> None:
    store = PgVectorStore()
    embedder = get_embedder("fastembed")
    vectors = embedder.embed(list(QUERIES))
    passed = 0
    for (query, expected), vector in zip(QUERIES.items(), vectors, strict=True):
        hits = store.search(vector, k=3)
        top = Counter(h.intent for h in hits).most_common(1)[0][0]
        ok = top == expected
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {query!r} -> {top} (score {hits[0].score})")
    print(f"::notice title=Semantic search check::{passed}/{len(QUERIES)} paraphrased queries "
          "matched the right intent")  # fmt: skip
    sys.exit(0 if passed >= len(QUERIES) - 1 else 1)


if __name__ == "__main__":
    main()
