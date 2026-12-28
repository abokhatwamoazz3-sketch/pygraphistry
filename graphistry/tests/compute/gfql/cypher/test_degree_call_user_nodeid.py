"""CALL graphistry.degree() with a user column named ``nodeId`` (#3260)."""

import pandas as pd
import pytest

import graphistry


ALL_ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]
QUERY = "CALL graphistry.degree() YIELD nodeId, degree RETURN nodeId, degree ORDER BY nodeId"
EXPECTED = [("a", 1), ("b", 2), ("c", 1)]


def _require_engine(engine: str) -> None:
    if engine in ("polars", "polars-gpu"):
        pytest.importorskip("polars")
    if engine == "cudf":
        pytest.importorskip("cudf", reason="cudf engine lane requires a GPU box (--gpus all)")
    if engine == "polars-gpu":
        pytest.importorskip("cudf", reason="polars-gpu lane requires a GPU box (--gpus all)")
        import importlib.util
        if importlib.util.find_spec("cudf_polars") is None:
            pytest.skip("polars-gpu lane requires cudf_polars (RAPIDS 26.02+ image)")


def _frame(pdf: pd.DataFrame, engine: str):
    if engine in ("polars", "polars-gpu"):
        import polars as pl
        return pl.from_pandas(pdf)
    if engine == "cudf":
        import cudf
        return cudf.from_pandas(pdf)
    return pdf


def _graph(engine: str, extra_nodes=None):
    nodes = pd.DataFrame({"id": ["a", "b", "c"], **(extra_nodes or {})})
    edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})
    return graphistry.nodes(_frame(nodes, engine), "id").edges(_frame(edges, engine), "s", "d")


def _rows(frame):
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    return [(str(r.nodeId), int(r.degree)) for r in frame.itertuples(index=False)]


@pytest.mark.parametrize("engine", ALL_ENGINES)
@pytest.mark.parametrize("indexed", [False, True])
def test_degree_call_ignores_user_column_named_nodeid(engine, indexed):
    _require_engine(engine)
    g = _graph(engine, {"nodeId": ["u", "v", "w"]})
    if indexed:
        index_engine = "polars" if engine == "polars-gpu" else engine
        g = g.create_index("node_id", engine=index_engine).gfql_index_edges("both", engine=index_engine)
    result = g.gfql(QUERY, engine=engine)
    assert list(result._nodes.columns) == ["nodeId", "degree"]
    assert _rows(result._nodes) == EXPECTED


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_degree_call_without_user_nodeid_column_is_unchanged(engine):
    _require_engine(engine)
    result = _graph(engine, {"note": ["u", "v", "w"]}).gfql(QUERY, engine=engine)
    assert _rows(result._nodes) == EXPECTED


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_degree_write_keeps_the_user_nodeid_column(engine):
    _require_engine(engine)
    result = _graph(engine, {"nodeId": ["u", "v", "w"]}).gfql("CALL graphistry.degree.write()", engine=engine)
    nodes = result._nodes.to_pandas() if hasattr(result._nodes, "to_pandas") else result._nodes
    assert nodes["nodeId"].tolist() == ["u", "v", "w"]
    assert nodes["degree"].tolist() == [1, 2, 1]
