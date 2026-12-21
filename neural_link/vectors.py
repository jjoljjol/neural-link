"""SQLite vector store: documents, chunks, embeddings and schema migration."""
from __future__ import annotations

import sqlite3
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

VECTORS_SCHEMA_VERSION = 1

_DOCUMENTS_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    node_id      TEXT PRIMARY KEY,
    path         TEXT NOT NULL,
    title        TEXT NOT NULL DEFAULT '',
    tags_json    TEXT NOT NULL DEFAULT '[]',
    sha256       TEXT NOT NULL,
    mtime        REAL NOT NULL,
    size         INTEGER NOT NULL DEFAULT 0,
    updated_at   TEXT NOT NULL
);
"""

_CHUNKS_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    TEXT PRIMARY KEY,
    node_id     TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content     TEXT NOT NULL,
    sha256      TEXT NOT NULL
);
"""

_EMBEDDINGS_SQL = """
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id       TEXT PRIMARY KEY,
    vector_blob    BLOB NOT NULL,
    dim            INTEGER NOT NULL CHECK (dim > 0),
    model          TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    provider       TEXT NOT NULL,
    device         TEXT NOT NULL,
    reused         INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL,
    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
);
"""

_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_chunks_node ON chunks(node_id);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_sha ON chunks(sha256);",
    "CREATE INDEX IF NOT EXISTS idx_embeddings_content ON embeddings(content_sha256);",
    "CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model, dim);",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def open_vectors(db_path: Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    migrate_vectors(conn)
    return conn


def migrate_vectors(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version;").fetchone()[0]
    if version > VECTORS_SCHEMA_VERSION:
        raise RuntimeError(
            f"vector database schema version {version} is newer than supported {VECTORS_SCHEMA_VERSION}"
        )
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
        conn.execute(_DOCUMENTS_SQL)
        conn.execute(_CHUNKS_SQL)
        conn.execute(_EMBEDDINGS_SQL)
        for statement in _INDEX_SQL:
            conn.execute(statement)
        if version < VECTORS_SCHEMA_VERSION:
            conn.execute(f"PRAGMA user_version = {VECTORS_SCHEMA_VERSION};")


def encode_vector(values: Iterable[float]) -> bytes:
    return array("f", (float(v) for v in values)).tobytes()


def decode_vector(blob: bytes) -> List[float]:
    values = array("f")
    values.frombytes(blob)
    return values.tolist()


def upsert_document(conn: sqlite3.Connection, doc: Dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO documents (node_id, path, title, tags_json, sha256, mtime, size, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(node_id) DO UPDATE SET
            path = excluded.path,
            title = excluded.title,
            tags_json = excluded.tags_json,
            sha256 = excluded.sha256,
            mtime = excluded.mtime,
            size = excluded.size,
            updated_at = excluded.updated_at;
        """,
        (
            doc["node_id"],
            doc["path"],
            doc["title"],
            doc["tags_json"],
            doc["sha256"],
            doc["mtime"],
            doc["size"],
            doc["updated_at"],
        ),
    )


def delete_document(conn: sqlite3.Connection, node_id: str) -> None:
    conn.execute("DELETE FROM chunks WHERE node_id = ?;", (node_id,))
    conn.execute("DELETE FROM documents WHERE node_id = ?;", (node_id,))


def replace_chunks(
    conn: sqlite3.Connection,
    node_id: str,
    chunks: List[Tuple[str, int, str, str]],
) -> None:
    """Replace all chunks for a document. Each tuple is (chunk_id, index, content, sha256)."""
    conn.execute("DELETE FROM chunks WHERE node_id = ?;", (node_id,))
    for chunk_id, index, content, sha256 in chunks:
        conn.execute(
            """
            INSERT INTO chunks (chunk_id, node_id, chunk_index, content, sha256)
            VALUES (?, ?, ?, ?, ?);
            """,
            (chunk_id, node_id, index, content, sha256),
        )


def load_embedding_cache(
    conn: sqlite3.Connection, model: str, dim: int
) -> Dict[str, Dict[str, Any]]:
    """Return a map content_sha256 -> existing embedding row for cache reuse."""
    cache: Dict[str, Dict[str, Any]] = {}
    rows = conn.execute(
        """
        SELECT content_sha256, vector_blob, dim, model, provider, device
        FROM embeddings
        WHERE model = ? AND dim = ?
        ORDER BY chunk_id;
        """,
        (model, dim),
    ).fetchall()
    for row in rows:
        sha = row["content_sha256"]
        if sha not in cache:
            cache[sha] = {
                "vector_blob": row["vector_blob"],
                "dim": row["dim"],
                "model": row["model"],
                "provider": row["provider"],
                "device": row["device"],
            }
    return cache


def store_embedding(
    conn: sqlite3.Connection,
    chunk_id: str,
    vector_blob: bytes,
    dim: int,
    model: str,
    content_sha256: str,
    provider: str,
    device: str,
    reused: bool = False,
) -> None:
    conn.execute(
        """
        INSERT INTO embeddings
            (chunk_id, vector_blob, dim, model, content_sha256, provider, device, reused, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(chunk_id) DO UPDATE SET
            vector_blob = excluded.vector_blob,
            dim = excluded.dim,
            model = excluded.model,
            content_sha256 = excluded.content_sha256,
            provider = excluded.provider,
            device = excluded.device,
            reused = excluded.reused,
            created_at = excluded.created_at;
        """,
        (
            chunk_id,
            vector_blob,
            dim,
            model,
            content_sha256,
            provider,
            device,
            1 if reused else 0,
            now_iso(),
        ),
    )


def fetch_vectors(
    conn: sqlite3.Connection, model: str, dim: int
) -> List[Tuple[str, str, str, str, bytes]]:
    """Return (chunk_id, node_id, path, content, vector_blob) ordered by chunk_id."""
    rows = conn.execute(
        """
        SELECT c.chunk_id, c.node_id, d.path, c.content, e.vector_blob
        FROM embeddings e
        JOIN chunks c ON c.chunk_id = e.chunk_id
        JOIN documents d ON d.node_id = c.node_id
        WHERE e.model = ? AND e.dim = ?
        ORDER BY c.chunk_id;
        """,
        (model, dim),
    ).fetchall()
    return [
        (row["chunk_id"], row["node_id"], row["path"], row["content"], row["vector_blob"])
        for row in rows
    ]


def vector_metrics(conn: sqlite3.Connection) -> Dict[str, Any]:
    def one(sql: str) -> int:
        return int(conn.execute(sql).fetchone()[0])

    return {
        "documents": one("SELECT count(*) FROM documents;"),
        "chunks": one("SELECT count(*) FROM chunks;"),
        "embeddings": one("SELECT count(*) FROM embeddings;"),
        "duplicate_chunk_contents": one(
            "SELECT count(*) FROM (SELECT sha256 FROM chunks GROUP BY sha256 HAVING count(*) > 1);"
        ),
        "orphan_chunks": one(
            "SELECT count(*) FROM chunks WHERE node_id NOT IN (SELECT node_id FROM documents);"
        ),
        "orphan_embeddings": one(
            "SELECT count(*) FROM embeddings WHERE chunk_id NOT IN (SELECT chunk_id FROM chunks);"
        ),
        "reused_embeddings": one("SELECT count(*) FROM embeddings WHERE reused = 1;"),
        "models": [
            {"model": row["model"], "dim": row["dim"], "device": row["device"], "count": row["n"]}
            for row in conn.execute(
                "SELECT model, dim, device, count(*) AS n FROM embeddings GROUP BY model, dim, device ORDER BY model;"
            )
        ],
    }
