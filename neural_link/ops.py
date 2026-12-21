"""Operational tools: metrics, orphan pruning and database guard."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from .config import store_paths
from .graph import (
    GRAPH_SCHEMA_VERSION,
    get_meta,
    graph_metrics,
    open_graph,
    rebuild_edges_and_clusters,
)
from .vectors import VECTORS_SCHEMA_VERSION, open_vectors, vector_metrics


def metrics(store_dir: Path) -> Dict[str, Any]:
    """Collect graph, vector, file and cache metrics for a store."""
    paths = store_paths(store_dir)
    result: Dict[str, Any] = {
        "store": str(Path(store_dir)),
        "graph_db_exists": paths["graph"].is_file(),
        "vectors_db_exists": paths["vectors"].is_file(),
    }
    if paths["graph"].is_file():
        graph = open_graph(paths["graph"])
        try:
            result["graph"] = graph_metrics(graph)
            raw = get_meta(graph, "last_index")
            result["last_index"] = json.loads(raw) if raw else {}
        finally:
            graph.close()
    if paths["vectors"].is_file():
        vectors = open_vectors(paths["vectors"])
        try:
            result["vectors"] = vector_metrics(vectors)
        finally:
            vectors.close()
    for key in ("graph", "vectors"):
        path = paths[key]
        result[f"{key}_db_bytes"] = path.stat().st_size if path.is_file() else 0
    return result


def prune_orphans(store_dir: Path) -> Dict[str, int]:
    """Remove orphan stub/tag nodes, dangling edges and chunks for missing documents."""
    paths = store_paths(store_dir)
    result = {
        "removed_stub_nodes": 0,
        "removed_tag_nodes": 0,
        "removed_dangling_edges": 0,
        "removed_chunks": 0,
        "removed_embeddings": 0,
    }
    if paths["graph"].is_file():
        graph = open_graph(paths["graph"])
        try:
            with graph:
                before = graph.execute(
                    "SELECT count(*) FROM nodes WHERE (node_type = 'wiki' AND status = 'stub') "
                    "AND node_id NOT IN (SELECT target_id FROM edges) "
                    "AND node_id NOT IN (SELECT source_id FROM edges);"
                ).fetchone()[0]
                graph.execute(
                    "DELETE FROM nodes WHERE (node_type = 'wiki' AND status = 'stub') "
                    "AND node_id NOT IN (SELECT target_id FROM edges) "
                    "AND node_id NOT IN (SELECT source_id FROM edges);"
                )
                result["removed_stub_nodes"] = int(before)
                before = graph.execute(
                    "SELECT count(*) FROM nodes WHERE node_type = 'tag' "
                    "AND node_id NOT IN (SELECT target_id FROM edges) "
                    "AND node_id NOT IN (SELECT source_id FROM edges);"
                ).fetchone()[0]
                graph.execute(
                    "DELETE FROM nodes WHERE node_type = 'tag' "
                    "AND node_id NOT IN (SELECT target_id FROM edges) "
                    "AND node_id NOT IN (SELECT source_id FROM edges);"
                )
                result["removed_tag_nodes"] = int(before)
                cur = graph.execute(
                    "DELETE FROM edges WHERE source_id NOT IN (SELECT node_id FROM nodes) "
                    "OR target_id NOT IN (SELECT node_id FROM nodes);"
                )
                result["removed_dangling_edges"] = int(cur.rowcount)
                rebuild_edges_and_clusters(graph)
        finally:
            graph.close()
    if paths["vectors"].is_file():
        vectors = open_vectors(paths["vectors"])
        try:
            with vectors:
                cur = vectors.execute(
                    "DELETE FROM chunks WHERE node_id NOT IN (SELECT node_id FROM documents);"
                )
                result["removed_chunks"] = int(cur.rowcount)
                cur = vectors.execute(
                    "DELETE FROM embeddings WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks);"
                )
                result["removed_embeddings"] = int(cur.rowcount)
        finally:
            vectors.close()
    return result


def checkpoint_wal(conn, mode: str = "PASSIVE") -> Dict[str, int]:
    """Run a SQLite WAL checkpoint and return busy/log/checkpointed counters."""
    valid = {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}
    mode = str(mode).upper()
    if mode not in valid:
        raise ValueError(f"invalid checkpoint mode: {mode}")
    row = conn.execute(f"PRAGMA wal_checkpoint({mode});").fetchone()
    return {"busy": int(row[0]), "log": int(row[1]), "checkpointed": int(row[2])}


def checkpoint(store_dir: Path, mode: str = "PASSIVE") -> Dict[str, Any]:
    """Checkpoint WAL files for the graph and vector stores."""
    paths = store_paths(store_dir)
    mode = str(mode).upper()
    result: Dict[str, Any] = {"mode": mode, "databases": {}}
    if paths["graph"].is_file():
        graph = open_graph(paths["graph"])
        try:
            result["databases"]["graph"] = checkpoint_wal(graph, mode)
        finally:
            graph.close()
    if paths["vectors"].is_file():
        vectors = open_vectors(paths["vectors"])
        try:
            result["databases"]["vectors"] = checkpoint_wal(vectors, mode)
        finally:
            vectors.close()
    return result


def db_guard(store_dir: Path) -> Dict[str, Any]:
    """Check SQLite integrity, foreign keys and schema versions (fail-closed report)."""
    paths = store_paths(store_dir)
    report: Dict[str, Any] = {"ok": True, "errors": [], "databases": {}}
    checks = (
        ("graph", paths["graph"], GRAPH_SCHEMA_VERSION),
        ("vectors", paths["vectors"], VECTORS_SCHEMA_VERSION),
    )
    for name, path, expected_version in checks:
        entry: Dict[str, Any] = {"path": str(path), "exists": path.is_file()}
        if not path.is_file():
            report["ok"] = False
            report["errors"].append(f"{name} database is missing")
            report["databases"][name] = entry
            continue
        if name == "graph":
            conn = open_graph(path)
        else:
            conn = open_vectors(path)
        try:
            version = conn.execute("PRAGMA user_version;").fetchone()[0]
            integrity = [row[0] for row in conn.execute("PRAGMA integrity_check;").fetchall()]
            foreign_keys = conn.execute("PRAGMA foreign_key_check;").fetchall()
            entry.update(
                {
                    "schema_version": version,
                    "expected_schema_version": expected_version,
                    "integrity_ok": integrity == ["ok"],
                    "foreign_key_violations": len(foreign_keys),
                    "journal_mode": conn.execute("PRAGMA journal_mode;").fetchone()[0],
                    "page_count": conn.execute("PRAGMA page_count;").fetchone()[0],
                    "freelist_count": conn.execute("PRAGMA freelist_count;").fetchone()[0],
                }
            )
            if version != expected_version:
                report["ok"] = False
                report["errors"].append(
                    f"{name} schema version {version} != expected {expected_version}"
                )
            if integrity != ["ok"]:
                report["ok"] = False
                report["errors"].append(f"{name} integrity check failed: {integrity[:3]}")
            if foreign_keys:
                report["ok"] = False
                report["errors"].append(f"{name} has {len(foreign_keys)} foreign key violations")
        finally:
            conn.close()
        report["databases"][name] = entry
    return report
