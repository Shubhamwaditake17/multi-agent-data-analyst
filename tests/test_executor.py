import pandas as pd

from app.executor import SafeExecutor
from app.sandbox import SandboxRunner


def test_sql_and_join(dataset):
    ex = SafeExecutor(dataset.tables)
    res = ex.execute("SELECT s.region, SUM(s.revenue) AS rev, MAX(t.target) AS target FROM sales s JOIN targets t USING(region) GROUP BY 1 ORDER BY 1", "sql")
    assert res.error is None
    assert res.df.to_dict("records")[0] == {"region": "EU", "rev": 470.0, "target": 400.0}


def test_python_series_becomes_frame(dataset):
    res = SafeExecutor(dataset.tables).execute("result = df.groupby('region')['revenue'].sum()", "python")
    assert res.error is None and list(res.df.columns) == ["region", "revenue"]


def test_python_scalar_and_other_table(dataset):
    res = SafeExecutor(dataset.tables).execute("result = targets['target'].sum()", "python")
    assert res.df.iloc[0, 0] == 750.0


def test_errors_are_reported(dataset):
    assert "Binder Error" in SafeExecutor(dataset.tables).execute("SELECT nope FROM sales", "sql").error
    assert "not allowed" in SafeExecutor(dataset.tables).execute("import os\nresult = 1", "python").error


def test_row_cap(dataset):
    big = pd.DataFrame({"n": range(1000)})
    res = SafeExecutor({"big": big}, max_rows=50).execute("SELECT * FROM big", "sql")
    assert len(res.df) == 50 and res.truncated


def test_sandbox_subprocess_roundtrip(dataset):
    runner = SandboxRunner(dataset.tables, timeout_s=30)
    res = runner.execute("SELECT region, COUNT(*) AS n FROM sales GROUP BY 1 ORDER BY 1", "sql")
    assert res.error is None and res.df["n"].tolist() == [3, 3]
    py = runner.execute("result = df.groupby('category')['profit'].sum().reset_index()", "python")
    assert py.error is None and len(py.df) == 2


def test_sandbox_kills_runaway_code(dataset):
    runner = SandboxRunner(dataset.tables, timeout_s=3)
    res = runner.execute("while True:\n    pass\nresult = 1", "python")
    assert res.df is None and "timed out" in res.error


def test_sandbox_has_no_secrets_in_env(dataset, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret")
    runner = SandboxRunner(dataset.tables, timeout_s=30)
    assert "GROQ_API_KEY" not in runner._env()


def test_sandbox_is_cached_per_dataset(dataset, settings):
    from dataclasses import replace

    from app.executor import make_executor
    s = replace(settings, sandbox_mode="subprocess")
    assert make_executor(dataset.tables, s) is make_executor({k: v.copy() for k, v in dataset.tables.items()}, s)
