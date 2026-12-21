"""SQLite knowledge graph: nodes, edges, clusters and schema migration."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

GRAPH_SCHEMA_VERSION = 1

_NODES_SQL = """
CREATE TABLE IF NOT EXISTS nodes (
    node_id       TEXT PRIMARY KEY,
    node_type     TEXT NOT NULL CHECK (length(node_type) > 0),
    name          TEXT NOT NULL,
    path          TEXT,
    status        TEXT NOT NULL DEFAULT 'active',
    sha256        TEXT,
    mtime         REAL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
"""

_EDGES_SQL = """
CREATE TABLE IF NOT EXISTS edges (
    edge_id       TEXT PRIMARY KEY,
    source_id     TEXT NOT NULL,
    target_id     TEXT NOT NULL,
    relation      TEXT NOT NULL,
    weight        REAL NOT NULL DEFAULT 1.0,
    evidence_text TEXT,
    FOREIGN KEY (source_id) REFERENCES nodes(node_id) ON DELETE CASCADE,
    FOREIGN KEY (target_id) REFERENCES nodes(node_id) ON DELETE CASCADE
);
"""

_CLUSTERS_SQL = """
CREATE TABLE IF NOT EXISTS clusters (
    cluster_id TEXT PRIMARY KEY,
    label      TEXT NOT NULL,
    node_count INTEGER NOT NULL DEFAULT 0,
    summary_md TEXT NOT NULL DEFAULT ''
);
"""

_LINKS_SQL = """
CREATE TABLE IF NOT EXISTS links (
    source_id    TEXT NOT NULL,
    position     INTEGER NOT NULL,
    target_raw   TEXT NOT NULL,
    target_key   TEXT NOT NULL,
    alias        TEXT,
    heading      TEXT,
    PRIMARY KEY (source_id, position),
    FOREIGN KEY (source_id) REFERENCES nodes(node_id) ON DELETE CASCADE
);
"""

_TAGS_SQL = """
CREATE TABLE IF NOT EXISTS file_tags (
    node_id TEXT NOT NULL,
    tag     TEXT NOT NULL,
    PRIMARY KEY (node_id, tag),
    FOREIGN KEY (node_id) REFERENCES nodes(node_id) ON DELETE CASCADE
);
"""

_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);",
    "CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);",
    "CREATE INDEX IF NOT EXISTS idx_edges_relation ON edges(relation);",
    "CREATE INDEX IF NOT EXISTS idx_links_source ON links(source_id);",
    "CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type);",
    "CREATE INDEX IF NOT EXISTS idx_nodes_path ON nodes(path);",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def open_graph(db_path: Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    migrate_graph(conn)
    return conn


def migrate_graph(conn: sqlite3.Connection) -> None:
    """Create tables and apply forward-only schema migrations."""
    version = conn.execute("PRAGMA user_version;").fetchone()[0]
    if version > GRAPH_SCHEMA_VERSION:
        raise RuntimeError(
            f"graph database schema version {version} is newer than supported {GRAPH_SCHEMA_VERSION}"
        )
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
        conn.execute(_NODES_SQL)
        conn.execute(_EDGES_SQL)
        conn.execute(_CLUSTERS_SQL)
        conn.execute(_LINKS_SQL)
        conn.execute(_TAGS_SQL)
        for statement in _INDEX_SQL:
            conn.execute(statement)
        if version < GRAPH_SCHEMA_VERSION:
            conn.execute(f"PRAGMA user_version = {GRAPH_SCHEMA_VERSION};")


def get_meta(conn: sqlite3.Connection, key: str, default: Optional[str] = None) -> Optional[str]:
    row = conn.execute("SELECT value FROM meta WHERE key = ?;", (key,)).fetchone()
    return row[0] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    payload = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
        (key, payload),
    )


def upsert_node(
    conn: sqlite3.Connection,
    node_id: str,
    node_type: str,
    name: str,
    path: Optional[str] = None,
    status: str = "active",
    sha256: Optional[str] = None,
    mtime: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    conn.execute(
        """
        INSERT INTO nodes (node_id, node_type, name, path, status, sha256, mtime, metadata_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(node_id) DO UPDATE SET
            node_type = excluded.node_type,
            name = excluded.name,
            path = excluded.path,
            status = excluded.status,
            sha256 = excluded.sha256,
            mtime = excluded.mtime,
            metadata_json = excluded.metadata_json;
        """,
        (
            node_id,
            node_type,
            name,
            path,
            status,
            sha256,
            mtime,
            json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True),
        ),
    )


def delete_node(conn: sqlite3.Connection, node_id: str) -> None:
    conn.execute("DELETE FROM nodes WHERE node_id = ?;", (node_id,))


def delete_edge(conn: sqlite3.Connection, source_id: str, target_id: str, relation: str) -> None:
    conn.execute(
        "DELETE FROM edges WHERE source_id = ? AND target_id = ? AND relation = ?;",
        (source_id, target_id, relation),
    )


def clear_derived_edges(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM edges WHERE relation IN ('wikilink', 'tag');")


def add_edge(
    conn: sqlite3.Connection,
    source_id: str,
    target_id: str,
    relation: str,
    weight: float = 1.0,
    evidence_text: str = "",
) -> None:
    edge_id = f"{source_id}|{relation}|{target_id}"
    conn.execute(
        """
        INSERT INTO edges (edge_id, source_id, target_id, relation, weight, evidence_text)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(edge_id) DO UPDATE SET
            weight = excluded.weight,
            evidence_text = excluded.evidence_text;
        """,
        (edge_id, source_id, target_id, relation, weight, evidence_text),
    )


def replace_file_links(
    conn: sqlite3.Connection,
    node_id: str,
    links: Iterable[Dict[str, Any]],
    tags: Iterable[str],
) -> None:
    conn.execute("DELETE FROM links WHERE source_id = ?;", (node_id,))
    for link in links:
        conn.execute(
            """
            INSERT INTO links (source_id, position, target_raw, target_key, alias, heading)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id, position) DO UPDATE SET
                target_raw = excluded.target_raw,
                target_key = excluded.target_key,
                alias = excluded.alias,
                heading = excluded.heading;
            """,
            (
                node_id,
                int(link["position"]),
                link["target"],
                link["key"],
                link.get("alias"),
                link.get("heading"),
            ),
        )
    conn.execute("DELETE FROM file_tags WHERE node_id = ?;", (node_id,))
    for tag in sorted(set(tags)):
        conn.execute("INSERT OR IGNORE INTO file_tags (node_id, tag) VALUES (?, ?);", (node_id, tag))


def remove_file_links(conn: sqlite3.Connection, node_id: str) -> None:
    conn.execute("DELETE FROM links WHERE source_id = ?;", (node_id,))
    conn.execute("DELETE FROM file_tags WHERE node_id = ?;", (node_id,))


def _resolve_wiki_targets(conn: sqlite3.Connection) -> Dict[str, str]:
    """Map normalized wiki target keys to file node IDs."""
    mapping: Dict[str, str] = {}
    rows = conn.execute(
        "SELECT node_id, name, path, metadata_json FROM nodes WHERE node_type = 'file' ORDER BY node_id;"
    ).fetchall()
    for row in rows:
        node_id = row["node_id"]
        keys = set()
        if row["path"]:
            rel = row["path"].replace("\\", "/")
            keys.add(rel.lower())
            if rel.lower().endswith(".md"):
                keys.add(rel[:-3].lower())
            stem = rel.rsplit("/", 1)[-1]
            if stem.lower().endswith(".md"):
                keys.add(stem[:-3].strip().lower())
        if row["name"]:
            keys.add(" ".join(row["name"].strip().lower().split()))
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
        except ValueError:
            metadata = {}
        title = metadata.get("title")
        if isinstance(title, str) and title.strip():
            keys.add(" ".join(title.strip().lower().split()))
        for alias in metadata.get("aliases", []) if isinstance(metadata.get("aliases"), list) else []:
            if isinstance(alias, str) and alias.strip():
                keys.add(" ".join(alias.strip().lower().split()))
        for key in keys:
            if key and key not in mapping:
                mapping[key] = node_id
    return mapping


def rebuild_edges_and_clusters(conn: sqlite3.Connection) -> Dict[str, int]:
    """Rebuild wikilink/tag edges, prune orphan wiki/tag nodes and recompute clusters.

    Edges are derived data: links are stored on files, edges connect them to
    resolved notes or numbered stub nodes (unresolved wikilinks).
    """
    targets = _resolve_wiki_targets(conn)
    clear_derived_edges(conn)

    link_rows = conn.execute(
        "SELECT source_id, target_raw, target_key, alias, heading FROM links ORDER BY source_id, position;"
    ).fetchall()

    # Remove stub nodes whose target now resolves to a real note.
    stale_stubs = []
    unresolved_keys = set()
    for row in link_rows:
        key = row["target_key"]
        if key not in targets:
            unresolved_keys.add(key)
    existing_stubs = {
        row[0]
        for row in conn.execute("SELECT node_id FROM nodes WHERE node_type = 'wiki' AND status = 'stub';")
    }
    for node_id in existing_stubs:
        key = node_id[len("wiki:"):]
        if key not in unresolved_keys:
            stale_stubs.append(node_id)
    for node_id in stale_stubs:
        delete_node(conn, node_id)

    for key in sorted(unresolved_keys):
        node_id = f"wiki:{key}"
        if key not in targets:
            upsert_node(conn, node_id, "wiki", key, status="stub")

    counts: Dict[str, int] = {}
    for row in link_rows:
        key = row["target_key"]
        target_id = targets.get(key, f"wiki:{key}")
        pair = (row["source_id"], target_id)
        counts[pair] = counts.get(pair, 0) + 1

    for (source_id, target_id), count in sorted(counts.items()):
        add_edge(
            conn,
            source_id,
            target_id,
            "wikilink",
            weight=float(count),
            evidence_text="",
        )

    tag_rows = conn.execute(
        "SELECT node_id, tag FROM file_tags ORDER BY node_id, tag;"
    ).fetchall()
    active_tags = set()
    for row in tag_rows:
        tag = row["tag"]
        tag_node = f"tag:{tag}"
        active_tags.add(tag_node)
        upsert_node(conn, tag_node, "tag", tag, status="active")
        add_edge(conn, row["node_id"], tag_node, "tag", weight=1.0)

    # Remove orphan tag and stub nodes.
    conn.execute(
        """
        DELETE FROM nodes
        WHERE (node_type = 'tag' OR (node_type = 'wiki' AND status = 'stub'))
          AND node_id NOT IN (SELECT target_id FROM edges)
          AND node_id NOT IN (SELECT source_id FROM edges);
        """
    )

    _rebuild_clusters(conn)
    return {"dangling_wikilinks": len(unresolved_keys), "wikilink_pairs": len(counts)}


def _rebuild_clusters(conn: sqlite3.Connection) -> None:
    """Compute connected components over wikilink edges (size >= 2)."""
    parent: Dict[str, str] = {}

    def find(node: str) -> str:
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    rows = conn.execute(
        "SELECT source_id, target_id FROM edges WHERE relation = 'wikilink';"
    ).fetchall()
    for row in rows:
        union(row["source_id"], row["target_id"])

    groups: Dict[str, List[str]] = {}
    for node in sorted(parent):
        groups.setdefault(find(node), []).append(node)
    components = [sorted(members) for members in groups.values() if len(members) >= 2]
    components.sort(key=lambda members: (-len(members), members[0]))

    conn.execute("DELETE FROM clusters;")
    for index, members in enumerate(components, start=1):
        cluster_id = f"cluster_{index:03d}"
        # Prefer a note name as the label; fall back to the first node ID.
        label = members[0]
        for member in members:
            if member.startswith("file:"):
                row = conn.execute(
                    "SELECT name FROM nodes WHERE node_id = ?;", (member,)
                ).fetchone()
                if row:
                    label = row["name"]
                    break
        summary = f"{len(members)} nodes connected by wikilinks"
        conn.execute(
            "INSERT INTO clusters (cluster_id, label, node_count, summary_md) VALUES (?, ?, ?, ?);",
            (cluster_id, label, len(members), summary),
        )


def graph_metrics(conn: sqlite3.Connection) -> Dict[str, Any]:
    def one(sql: str) -> int:
        return int(conn.execute(sql).fetchone()[0])

    return {
        "nodes": one("SELECT count(*) FROM nodes;"),
        "files": one("SELECT count(*) FROM nodes WHERE node_type = 'file';"),
        "wiki_pages": one("SELECT count(*) FROM nodes WHERE node_type = 'wiki';"),
        "stub_wikilinks": one("SELECT count(*) FROM nodes WHERE node_type = 'wiki' AND status = 'stub';"),
        "tags": one("SELECT count(*) FROM nodes WHERE node_type = 'tag';"),
        "edges": one("SELECT count(*) FROM edges;"),
        "wikilink_edges": one("SELECT count(*) FROM edges WHERE relation = 'wikilink';"),
        "tag_edges": one("SELECT count(*) FROM edges WHERE relation = 'tag';"),
        "clusters": one("SELECT count(*) FROM clusters;"),
        "orphan_file_nodes": one(
            """
            SELECT count(*) FROM nodes n
            WHERE n.node_type = 'file'
              AND NOT EXISTS (
                SELECT 1 FROM edges e WHERE e.source_id = n.node_id OR e.target_id = n.node_id
              );
            """
        ),
    }
