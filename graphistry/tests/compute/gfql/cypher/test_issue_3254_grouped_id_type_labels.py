"""#3254: whole-node grouping must keep ``id``, ``type`` and ``labels`` node properties."""
import pandas as pd
import pytest

import graphistry

# Other engines raise NotImplementedError for this row op shape (parity-or-error), so pandas is the lane here.
ENGINES = ["pandas"]
pytestmark = pytest.mark.filterwarnings("ignore:GFQL. property")

PROJECTION = "RETURN n.node_id AS k, n.id AS v, n.type AS t, n.labels AS l, n.name AS who ORDER BY k"
DIRECT = "MATCH (n) " + PROJECTION
GROUPED = [
    "MATCH (n) WITH n, count(*) AS c " + PROJECTION,
    "MATCH (n)-[]->(m) WITH n, count(*) AS c " + PROJECTION,
]


def _graph(nodes, engine, index=False):
    edges = pd.DataFrame({"s": list(nodes["node_id"]), "d": list(nodes["node_id"])[1:] + list(nodes["node_id"])[:1]})
    g = graphistry.nodes(nodes, "node_id").edges(edges, "s", "d")
    return g.gfql_index_all(engine=engine) if index else g


def _rows(g, query, engine):
    out = g.gfql(query, engine=engine)._nodes
    return [tuple(None if pd.isna(v) else v for v in row) for row in out[["k", "v", "t", "l", "who"]].itertuples(index=False)]


def _cols(**extra):
    return {"node_id": ["x", "y", "z"], "name": ["A", "B", "C"], **extra}


CASES = [
    pytest.param(_cols(id=["a", "b", "c"], type=["t1", "t2", "t3"], labels=["l1", "l2", "l3"]), id="string-id"),
    pytest.param(_cols(id=[10, 11, 12], type=["t1", "t2", "t3"], labels=["l1", "l2", "l3"]), id="integer-id"),
    pytest.param(_cols(id=["x", "y", "z"], type=["t1", "t2", "t3"], labels=["l1", "l2", "l3"]), id="id-equals-bound-id"),
    pytest.param(_cols(id=["a", None, "c"], type=["t1", None, "t3"], labels=[None, "l2", "l3"]), id="nulls"),
    pytest.param(_cols(type=["t1", "t2", "t3"]), id="missing-id-and-labels"),
    pytest.param(_cols(), id="control-ordinary-names"),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("index", [False, True])
@pytest.mark.parametrize("columns", CASES)
def test_whole_node_grouping_keeps_id_type_and_labels(columns, index, engine):
    g = _graph(pd.DataFrame(columns), engine, index=index)
    expected = _rows(g, DIRECT, engine)
    assert [row[0] for row in expected] == ["x", "y", "z"]
    for query in GROUPED:
        assert _rows(g, query, engine) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_grouped_values_match_the_node_table(engine):
    nodes = pd.DataFrame(_cols(id=[10, 11, 12], type=["t1", "t2", "t3"], labels=["l1", "l2", "l3"]))
    rows = _rows(_graph(nodes, engine), GROUPED[0], engine)
    assert rows == [("x", 10, "t1", "l1", "A"), ("y", 11, "t2", "l2", "B"), ("z", 12, "t3", "l3", "C")]
    assert all(isinstance(row[1], int) for row in rows)


@pytest.mark.parametrize("engine", ENGINES)
def test_grouped_entity_rendering_is_unchanged(engine):
    nodes = pd.DataFrame(_cols(id=["a", "b", "c"], type=["t1", "t2", "t3"], labels=["l1", "l2", "l3"]))
    out = _graph(nodes, engine).gfql("MATCH (n) WITH n, count(*) AS c RETURN n ORDER BY n.node_id", engine=engine)._nodes
    assert out["n"].to_list() == ["(:t1 {name: 'A'})", "(:t2 {name: 'B'})", "(:t3 {name: 'C'})"]
