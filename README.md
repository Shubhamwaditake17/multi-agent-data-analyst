# Multi-Agent Data Analyst

Ask questions about one or more CSV tables in plain English. Six specialised agents plan, query, verify,
visualise and report, and the UI shows every step, retry and token as it happens.

```
Question ─► Input Guardrail ─► Schema Agent ─► Planner Agent ─► Code Agent ◄────────┐
               │ reject          Qdrant          Pydantic-validated  DuckDB SQL/pandas │ retry ≤ MAX_RETRIES
               ▼                 semantic memory plan               subprocess sandbox │ (critic feedback)
              END                                                        │             │
                                                                         ▼             │
                                       Report Agent ◄─ Viz Agent ◄─ Critic Agent ──────┘
                                       grounded         Plotly       result guardrail + LLM audit
                                       summary                       saves approved queries to Qdrant
```

## What's in the box

| Area | Implementation |
|---|---|
| Orchestration | LangGraph `StateGraph`, conditional retry edges, fatal-error routing to a failure report |
| Agents (one file each) | `app/agents/` schema, planner, code, critic, viz, report |
| LLM gateway | Gemini + Groq, key/model resolution, transient-error retries, auth-error classification, JSON repair, per-call token telemetry |
| Guardrails | Input (length, injection, relevance), code (SQL keyword scan, Python AST allow-list), result (errors, empty, all-NULL) |
| Sandbox | Generated code runs in a child process: scrubbed env (no API keys), hard timeout, CPU/memory limits |
| Memory | Qdrant schema vectors + critic-approved queries; real embeddings via `fastembed` with automatic hashing fallback |
| Multi-table | Every CSV in `DATA_DIR` (or uploaded) becomes a joinable table; join keys are detected |
| Follow-ups | Previous questions and code are passed as context |
| Persistence | SQLite run history, reloadable from the sidebar |
| REST API | FastAPI: `/v1/analyze`, SSE `/v1/analyze/stream`, API-key auth, rate limiting, `/health`, `/ready` |
| UI | Live animated pipeline diagram, step feed, chart customizer, RAG inspector, data explorer, observability, evaluation and "How it works" tabs |
| Quality | pytest suite (guardrails, sandbox, pipeline, API, eval), ruff, GitHub Actions CI |
| Evaluation | 30 benchmark questions (easy / medium / hard) scored against reference SQL, with a no-retry ablation |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add GOOGLE_API_KEY or GROQ_API_KEY
streamlit run app/main.py       # UI  → http://localhost:8501
uvicorn app.api:app --port 8000 # API → http://localhost:8000/docs
```

The first run downloads the embedding model (~130 MB). Set `EMBEDDING_PROVIDER=hash` to skip it.

### API example

```bash
curl -s localhost:8000/v1/analyze -H 'Content-Type: application/json' -H 'X-API-Key: $API_KEY' \
  -d '{"question": "Compare 2025 revenue with the target by region"}' | jq '.report, .code'
```

## Evaluate it

```bash
python -m evaluation.run --provider groq --compare-no-retry --sleep 2
```

This writes `evaluation/results/latest.{json,md}` (and `latest_no_retry.*`); the **Evaluation** tab picks them up.
Commit those files so reviewers see real numbers. `--dry-run` swaps the LLM for a scripted oracle to check the harness itself.

Scoring is order-insensitive: every numeric column of the reference result must appear in the answer (±2%), and
non-date label columns must match. It measures *answer correctness*, not code similarity.

## Test it

```bash
pip install -r requirements-dev.txt
pytest -q && ruff check .
```

Tests use a scripted LLM, so they need no network or API key.

## Deployment checklist

- All config is environment-driven (`.env.example` lists everything). No local state is required except the optional SQLite file.
- Point `QDRANT_URL` at a managed/shared Qdrant for multi-replica deployments; otherwise each process has its own in-memory store.
- Public demo: set `APP_PASSWORD`, `MAX_QUERIES_PER_SESSION`, `API_KEY` and `RATE_LIMIT_PER_MINUTE` so strangers cannot burn your LLM quota.
- Run the container with a read-only filesystem, CPU/memory limits and no outbound network except your LLM and Qdrant hosts. The subprocess sandbox is defence in depth, not a security boundary on its own.
- `SANDBOX_MEMORY_MB` is enforced on Linux only. Mount a writable volume at `data/` if you want run history to persist.
- Set `LOG_FORMAT=json` for log aggregation. LangSmith tracing works by setting the standard `LANGCHAIN_TRACING_V2` / `LANGCHAIN_API_KEY` variables.

## Design decisions

- **SQL first.** DuckDB SQL is easier to verify and safer to run than free-form Python; pandas is the fallback.
- **A critic with two layers.** Deterministic result checks catch hard failures cheaply; the LLM audit catches semantic mistakes. Retries feed concrete feedback to the Code Agent.
- **Degrade, don't die.** Planner, critic and viz fall back to rules if the LLM misbehaves; only auth/model errors abort the run.
- **Verified memory.** Only critic-approved queries are stored, so retrieval reinforces correct patterns.
- **One engine, two interfaces.** UI, API and evaluation harness all call `app/services.py`.

## Known limitations

- The in-memory rate limiter and session counters are per process; use Redis (or an API gateway) behind multiple replicas.
- Datasets are loaded fully into memory; this targets analyst-sized CSVs, not warehouses.
- Python execution is restricted by an AST allow-list plus process isolation, but no sandbox is perfect: treat untrusted public traffic accordingly.
- Benchmark accuracy depends on the model you choose; the harness exists so you can measure it rather than guess.
