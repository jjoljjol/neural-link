import sqlite3

import pytest

from neural_link.graph import GRAPH_SCHEMA_VERSION, open_graph
from neural_link.ops import db_guard, metrics, prune_orphans
from neural_link.vectors import VECTORS_SCHEMA_VERSION, open_vectors


def test_fresh_schema_versions_and_tables(tmp_path):
    graph = open_graph(tmp_path / "graph.sqlite")
    vectors = open_vectors(tmp_path / "vectors.sqlite")
    try:
        assert graph.execute("PRAGMA user_version;").fetchone()[0] == GRAPH_SCHEMA_VERSION
        assert vectors.execute("PRAGMA user_version;").fetchone()[0] == VECTORS_SCHEMA_VERSION
        graph_tables = {
            row[0] for row in graph.execute("SELECT name FROM sqlite_master WHERE type = 'table';")
        }
        assert {"nodes", "edges", "clusters", "links", "file_tags", "meta"} <= graph_tables
        vector_tables = {
            row[0] for row in vectors.execute("SELECT name FROM sqlite_master WHERE type = 'table';")
        }
        assert {"documents", "chunks", "embeddings", "meta"} <= vector_tables
    finally:
        graph.close()
        vectors.close()


def test_migration_from_zero(tmp_path):
    graph_path = tmp_path / "graph.sqlite"
    raw = sqlite3.connect(graph_path)
    raw.execute("PRAGMA user_version = 0;")
    raw.close()
    graph = open_graph(graph_path)
    try:
        assert graph.execute("PRAGMA user_version;").fetchone()[0] == GRAPH_SCHEMA_VERSION
    finally:
        graph.close()


def test_future_schema_is_rejected(tmp_path):
    graph_path = tmp_path / "graph.sqlite"
    raw = sqlite3.connect(graph_path)
    raw.execute("PRAGMA user_version = 999;")
    raw.close()
    with pytest.raises(RuntimeError):
        open_graph(graph_path)


def test_foreign_key_cascade(tmp_path):
    graph = open_graph(tmp_path / "graph.sqlite")
    try:
        with graph:
            graph.execute(
                "INSERT INTO nodes (node_id, node_type, name) VALUES ('file:a.md', 'file', 'A');"
            )
            graph.execute(
                "INSERT INTO nodes (node_id, node_type, name) VALUES ('tag:t', 'tag', 't');"
            )
            graph.execute(
                "INSERT INTO edges (edge_id, source_id, target_id, relation) "
                "VALUES ('e1', 'file:a.md', 'tag:t', 'tag');"
            )
            graph.execute("DELETE FROM nodes WHERE node_id = 'file:a.md';")
        assert graph.execute("SELECT count(*) FROM edges;").fetchone()[0] == 0
    finally:
        graph.close()


def test_db_guard_and_prune(make_vault, tmp_path):
    from neural_link.config import Settings
    from neural_link.indexer import VaultIndexer

    vault = make_vault({"a.md": "# A\n\nText.\n"})
    store = tmp_path / "store"
    VaultIndexer(vault, store, Settings(device="cpu")).run(full=True)
    report = db_guard(store)
    assert report["ok"] is True
    assert report["databases"]["graph"]["integrity_ok"]
    assert report["databases"]["vectors"]["foreign_key_violations"] == 0

    graph = open_graph(store / "graph.sqlite")
    vectors = open_vectors(store / "vectors.sqlite")
    try:
        with graph:
            graph.execute(
                "INSERT INTO nodes (node_id, node_type, name, status) "
                "VALUES ('wiki:orphan', 'wiki', 'orphan', 'stub');"
            )
        with vectors:
            vectors.execute(
                "INSERT INTO chunks (chunk_id, node_id, chunk_index, content, sha256) "
                "VALUES ('ghost#c0', 'file:ghost.md', 0, 'ghost', 'x');"
            )
    finally:
        graph.close()
        vectors.close()

    pruned = prune_orphans(store)
    assert pruned["removed_stub_nodes"] == 1
    assert pruned["removed_chunks"] == 1
    payload = metrics(store)
    assert payload["graph"]["nodes"] == 1
    assert payload["vectors"]["chunks"] == 1
