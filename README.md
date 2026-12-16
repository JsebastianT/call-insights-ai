# Call Insights AI

![CI](https://github.com/JsebastianT/call-insights-ai/actions/workflows/ci.yml/badge.svg)
![Claude](https://img.shields.io/badge/LLM-Claude-D97757)
![pgvector](https://img.shields.io/badge/pgvector-HNSW-336791?logo=postgresql&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

A pipeline that turns voicebot call transcripts into **structured insights with an LLM** and makes
every call **searchable by meaning** with embeddings in PostgreSQL + pgvector.

Ask *"customers billed two separate times for one purchase"* and it finds the calls where people said
*"I was charged twice for the same order"*, even though the words are different.

## What it does

```mermaid
flowchart LR
    T[Call transcripts<br/>bot + customer turns] --> E[Enrich<br/>Claude → JSON]
    E --> V[Validate<br/>Pydantic schema]
    V --> M[Embed<br/>bge-small · 384 dims]
    M --> DB[(PostgreSQL<br/>pgvector + HNSW)]
    DB --> API[FastAPI<br/>/search · /insights]
```

For each call, the LLM returns a structured record that is validated before it is stored:

```json
{
  "intent": "double_charge",
  "sentiment": -0.6,
  "resolution": "escalated",
  "summary": "Customer was charged twice for one order and was transferred to a specialist.",
  "pain_point": "duplicate card charge"
}
```

| Step | Detail |
| --- | --- |
| **Enrich** | Claude reads the transcript and returns intent, sentiment, resolution, a one-line summary and the pain point as JSON (temperature 0). |
| **Validate** | A Pydantic schema enforces allowed intents and value ranges. Invalid answers are retried, then rejected, so bad output never reaches the database. |
| **Embed** | The customer's words plus the summary are embedded with `BAAI/bge-small-en-v1.5` (ONNX, runs on CPU, no GPU needed). |
| **Store** | One table with the insight columns and a `vector(384)` column, indexed with HNSW for cosine search. Re-running the pipeline updates rows in place. |
| **Serve** | `POST /search` returns the closest calls to any question; `GET /insights` returns totals, bot resolution rate and sentiment per intent. |

## Run it

```bash
git clone https://github.com/JsebastianT/call-insights-ai.git
cd call-insights-ai
pip install -r requirements-dev.txt
docker compose up -d                      # PostgreSQL with pgvector
cp .env.example .env                      # add your ANTHROPIC_API_KEY
export $(cat .env | xargs)

python -m call_insights.pipeline          # enrich with Claude, embed, index 400 calls
uvicorn call_insights.api:app --reload    # http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/search -H "Content-Type: application/json" \
  -d '{"query": "customers billed two separate times for one purchase", "k": 3}'
```

**No API key?** `python -m call_insights.pipeline --enricher keyword` uses an offline rules baseline
instead of the LLM, so everything else (embeddings, pgvector, the API) still works.

## Tests and CI

- **Unit tests:** the LLM enricher with a fake client (valid JSON, invalid output and retries, giving up),
  the keyword baseline (over 90% intent agreement on generated calls), in-memory search ranking and the API.
- **Semantic search job:** GitHub Actions starts PostgreSQL with pgvector, indexes 400 calls with the real
  embedding model and asks **7 paraphrased questions that share no wording with the transcripts**. The
  build fails unless the right kind of call comes back. Latest run: **7 of 7 queries matched the right
  intent.**

The LLM step is tested with a fake client so CI stays free and deterministic; run the pipeline with
your own key to use Claude.

## Project structure

```
call_insights/
  transcripts.py   seeded generator for realistic bot/customer calls (7 intents)
  schema.py        Pydantic models for calls and insights
  enrich.py        LLM enricher (Claude) and offline keyword baseline
  embeddings.py    fastembed model and an offline hashing embedder for tests
  store.py         pgvector store (HNSW) and in-memory store
  pipeline.py      enrich → embed → store
  api.py           FastAPI: /search, /insights
scripts/semantic_check.py   paraphrase test used in CI
data/transcripts.jsonl      400 generated calls
```

## Why this project

It builds on my work on an AI voicebot product: the data engineering that turns raw conversations into
something a business can search and measure.

## Author

**Juan Sebastián Torres García**: Data Engineer | Software Engineer
[LinkedIn](https://www.linkedin.com/in/sebastian-torres-data)
