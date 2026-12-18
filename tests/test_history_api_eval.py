import json

import pandas as pd
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.history import RunStore
from app.services import run_analysis
from evaluation.cases import CASES
from evaluation.oracle import OracleGateway
from evaluation.run import evaluate, reference_result
from evaluation.scoring import results_match

GOOD = "SELECT region, SUM(revenue) AS revenue FROM sales GROUP BY region ORDER BY 2 DESC"


# ---------------- run history ----------------
def test_run_store_roundtrip(dataset, settings, store, tmp_path):
    state = run_analysis("Show revenue by region", dataset, OracleGateway(settings, GOOD), store, settings)
    runs = RunStore(tmp_path / "h.db")
    run_id = runs.save(state, 1.5, "groq", "oracle")
    assert runs.list()[0]["id"] == run_id
    loaded = runs.get(run_id)
    assert loaded["status"] == "complete" and len(loaded["result_df"]) == 2 and loaded["steps"]
    m = runs.metrics()
    assert m.loc[0, "tokens_in"] > 0 and runs.get(999) is None


# ---------------- REST API ----------------
def make_client(settings, dataset, store, **overrides):
    s = Settings(**{**settings.__dict__, **overrides})
    app = create_app(s, gateway_factory=lambda p, m: OracleGateway(s, GOOD), store=store, dataset=dataset, run_store=RunStore(":memory:" if False else s.runs_db))
    return TestClient(app)


def test_api_health_ready_dataset(settings, dataset, store):
    c = make_client(settings, dataset, store)
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/ready").json()["tables"] == ["sales", "targets"]
    assert "region" in c.get("/v1/dataset").json()["tables"]["sales"]["columns"]


def test_api_analyze_and_runs(settings, dataset, store):
    c = make_client(settings, dataset, store)
    body = c.post("/v1/analyze", json={"question": "Show revenue by region"}).json()
    assert body["status"] == "complete" and body["columns"] == ["region", "revenue"] and body["figure"]["data"]
    assert body["usage"]["llm_calls"] >= 4 and body["history_entry"]["question"]
    assert c.get("/v1/runs").json()[0]["id"] == body["run_id"]


def test_api_auth_and_rate_limit(settings, dataset, store):
    c = make_client(settings, dataset, store, api_key="s3cret", rate_limit_per_minute=2)
    assert c.get("/v1/runs").status_code == 401
    h = {"X-API-Key": "s3cret"}
    assert c.get("/v1/runs", headers=h).status_code == 200
    assert c.get("/v1/runs", headers=h).status_code == 200
    assert c.get("/v1/runs", headers=h).status_code == 429


def test_api_validation_and_stream(settings, dataset, store):
    c = make_client(settings, dataset, store)
    assert c.post("/v1/analyze", json={"question": "x"}).status_code == 422
    with c.stream("POST", "/v1/analyze/stream", json={"question": "Show revenue by region"}) as r:
        text = "".join(r.iter_text())
    assert text.count("event: step") == 7 and "event: result" in text
    final = json.loads(text.split("event: result\ndata: ")[1].split("\n\n")[0])
    assert final["status"] == "complete"


# ---------------- evaluation harness ----------------
def test_scoring_semantics():
    exp = pd.DataFrame({"region": ["EU", "US"], "revenue": [470.0, 430.0]})
    assert results_match(exp, pd.DataFrame({"r": ["us", "eu"], "total": [430.004, 469.9]})).ok
    assert not results_match(exp, pd.DataFrame({"region": ["EU", "US"], "revenue": [1.0, 2.0]})).ok
    assert not results_match(exp, exp.head(1)).ok
    assert not results_match(exp, None).ok
    assert not results_match(exp, pd.DataFrame({"region": ["EU", "XX"], "revenue": [470.0, 430.0]})).ok


def test_every_reference_query_executes_on_sample_data(settings):
    from app.services import default_dataset
    ds = default_dataset(settings)
    for case in CASES:
        ref = reference_result(ds, case.sql)
        assert not ref.empty, f"{case.id} returns no rows"


def test_harness_dry_run_scores_100(settings):
    from app.qdrant_store import QdrantStore
    from app.services import default_dataset
    ds = default_dataset(settings)
    report = evaluate(CASES[:6] + CASES[-3:], ds, settings, QdrantStore(settings), lambda c: OracleGateway(settings, sql=c.sql), 2, progress=lambda *_: None)
    assert report["accuracy_pct"] == 100.0 and report["n_cases"] == 9


def test_harness_detects_wrong_answers(settings):
    from app.qdrant_store import QdrantStore
    from app.services import default_dataset
    ds = default_dataset(settings)
    wrong = lambda c: OracleGateway(settings, sql="SELECT region, COUNT(*) AS n FROM sales GROUP BY region")  # noqa: E731
    report = evaluate(CASES[4:5], ds, settings, QdrantStore(settings), wrong, 0, progress=lambda *_: None)
    assert report["accuracy_pct"] == 0.0 and report["execution_success_pct"] == 100.0
