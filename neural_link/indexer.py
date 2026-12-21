"""Vault scanner and incremental indexer."""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .accelerator import Accelerator, ThermalGuard
from .config import Settings, store_paths
from .embedding import Embedder
from .graph import (
    delete_node,
    get_meta,
    open_graph,
    rebuild_edges_and_clusters,
    remove_file_links,
    replace_file_links,
    set_meta,
    upsert_node,
)
from .parser import chunk_text, parse_markdown
from .vectors import (
    delete_document,
    encode_vector,
    load_embedding_cache,
    open_vectors,
    replace_chunks,
    store_embedding,
    upsert_document,
)


def _now_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iter_vault_files(vault: Path, excluded_dirs: Tuple[str, ...]) -> List[str]:
    """Return sorted relative Markdown paths in the vault."""
    vault = Path(vault)
    excluded = set(excluded_dirs)
    results: List[str] = []
    for dirpath, dirnames, filenames in os.walk(vault):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded)
        for filename in sorted(filenames):
            if not filename.lower().endswith(".md"):
                continue
            full = Path(dirpath) / filename
            results.append(full.relative_to(vault).as_posix())
    return sorted(results)


class VaultIndexer:
    def __init__(
        self,
        vault: Path,
        store_dir: Path,
        settings: Optional[Settings] = None,
        accelerator: Optional[Accelerator] = None,
    ) -> None:
        self.vault = Path(vault).resolve()
        self.store_dir = Path(store_dir)
        self.paths = store_paths(self.store_dir)
        self.settings = settings or Settings()
        if accelerator is None:
            guard = ThermalGuard(
                enabled=self.settings.thermal_guard,
                pause_c=self.settings.thermal_pause_c,
                abort_c=self.settings.thermal_abort_c,
            )
            accelerator = Accelerator.create(
                self.settings.device, self.settings.gpu_memory_mb, guard
            )
        self.accelerator = accelerator
        self.embedder = Embedder(dim=self.settings.dim, accelerator=self.accelerator)

    def run(self, full: bool = False) -> Dict[str, Any]:
        if not self.vault.is_dir():
            raise FileNotFoundError(f"vault directory not found: {self.vault}")
        graph = open_graph(self.paths["graph"])
        vectors = open_vectors(self.paths["vectors"])
        try:
            return self._run(graph, vectors, full)
        finally:
            graph.close()
            vectors.close()

    def _run(self, graph, vectors, full: bool) -> Dict[str, Any]:
        settings = self.settings
        started = time.time()
        stats: Dict[str, Any] = {
            "mode": "full" if full else "incremental",
            "files_scanned": 0,
            "files_indexed": 0,
            "files_unchanged": 0,
            "files_deleted": 0,
            "chunks_written": 0,
            "embeddings_computed": 0,
            "embeddings_reused": 0,
            "wikilinks": 0,
            "tags": 0,
            "device": self.accelerator.device_label,
        }
        if full:
            with graph:
                graph.execute("DELETE FROM edges;")
                graph.execute("DELETE FROM clusters;")
                graph.execute("DELETE FROM links;")
                graph.execute("DELETE FROM file_tags;")
                graph.execute("DELETE FROM nodes;")
                set_meta(graph, "last_index", "{}")
            with vectors:
                vectors.execute("DELETE FROM embeddings;")
                vectors.execute("DELETE FROM chunks;")
                vectors.execute("DELETE FROM documents;")

        files = iter_vault_files(self.vault, settings.excluded_dirs)
        existing = {
            row["node_id"]: {
                "path": row["path"],
                "sha256": row["sha256"],
                "mtime": row["mtime"],
                "size": row["size"],
            }
            for row in vectors.execute(
                "SELECT node_id, path, sha256, mtime, size FROM documents;"
            ).fetchall()
        }
        current_node_ids = {f"file:{rel}" for rel in files}

        # 1. Delete documents that no longer exist in the vault.
        with graph, vectors:
            for node_id in sorted(existing):
                if node_id not in current_node_ids:
                    delete_document(vectors, node_id)
                    remove_file_links(graph, node_id)
                    delete_node(graph, node_id)
                    stats["files_deleted"] += 1

        cache = load_embedding_cache(vectors, self.embedder.model, settings.dim)
        pending: List[Dict[str, str]] = []
        last_thermal_check = 0.0

        # 2. Parse changed files; write documents, graph metadata and chunks.
        for rel in files:
            stats["files_scanned"] += 1
            now = time.monotonic()
            # Bulk parsing/chunking is CPU work. When the thermal guard is
            # enabled, check at most every 10 files or every 2 seconds.
            if (
                stats["files_scanned"] == 1
                or stats["files_scanned"] % 10 == 0
                or (now - last_thermal_check) >= 2.0
            ):
                self.accelerator.thermal.check()
                last_thermal_check = time.monotonic()
            full_path = self.vault / rel
            node_id = f"file:{rel}"
            try:
                file_stat = full_path.stat()
            except OSError:
                stats["files_unchanged"] += 1
                continue
            previous = existing.get(node_id)
            # Fast incremental skip: same path, size and mtime means unchanged
            # content, so avoid reading and hashing the file every cycle.
            if (
                not full
                and previous is not None
                and previous["size"] == file_stat.st_size
                and abs(float(previous["mtime"]) - file_stat.st_mtime) < 1e-6
            ):
                stats["files_unchanged"] += 1
                continue
            try:
                raw = full_path.read_bytes()
            except OSError:
                stats["files_unchanged"] += 1
                continue
            sha256 = hashlib.sha256(raw).hexdigest()
            if not full and previous is not None and previous["sha256"] == sha256:
                stats["files_unchanged"] += 1
                continue

            text = raw.decode("utf-8", errors="replace")
            parsed = parse_markdown(text)
            title = parsed.title or Path(rel).stem
            aliases = parsed.frontmatter.get("aliases", [])
            if isinstance(aliases, str):
                aliases = [aliases]
            if not isinstance(aliases, list):
                aliases = []

            chunks = chunk_text(parsed.body, settings.max_chunk_chars)
            chunks = chunks[: settings.max_chunks_per_doc]
            chunk_rows: List[Tuple[str, int, str, str]] = []
            for index, content in enumerate(chunks):
                chunk_id = f"{node_id}#c{index}"
                content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
                chunk_rows.append((chunk_id, index, content, content_sha))

            with graph, vectors:
                upsert_document(
                    vectors,
                    {
                        "node_id": node_id,
                        "path": rel,
                        "title": title,
                        "tags_json": json.dumps(parsed.tags, ensure_ascii=False),
                        "sha256": sha256,
                        "mtime": file_stat.st_mtime,
                        "size": file_stat.st_size,
                        "updated_at": _now_timestamp(),
                    },
                )
                upsert_node(
                    graph,
                    node_id,
                    "file",
                    title,
                    path=rel,
                    status="indexed",
                    sha256=sha256,
                    mtime=file_stat.st_mtime,
                    metadata={"title": title, "aliases": aliases, "tags": parsed.tags},
                )
                replace_file_links(
                    graph,
                    node_id,
                    [
                        {
                            "target": link.target,
                            "key": link.key,
                            "alias": link.alias,
                            "heading": link.heading,
                            "position": link.position,
                        }
                        for link in parsed.wikilinks
                    ],
                    parsed.tags,
                )
                # Deleting old chunks cascades to old embeddings. The cache map
                # was loaded before this run, so unchanged content is reused.
                replace_chunks(vectors, node_id, chunk_rows)

            for chunk_id, _index, content, content_sha in chunk_rows:
                cached = cache.get(content_sha)
                if cached is not None:
                    with vectors:
                        store_embedding(
                            vectors,
                            chunk_id,
                            cached["vector_blob"],
                            cached["dim"],
                            cached["model"],
                            content_sha,
                            cached["provider"],
                            cached["device"],
                            reused=True,
                        )
                    stats["embeddings_reused"] += 1
                else:
                    pending.append(
                        {
                            "chunk_id": chunk_id,
                            "content": content,
                            "content_sha": content_sha,
                        }
                    )

            stats["files_indexed"] += 1
            stats["chunks_written"] += len(chunk_rows)
            stats["wikilinks"] += len(parsed.wikilinks)
            stats["tags"] += len(parsed.tags)

        # 3. Embed unique new content once, in batches (GPU by default).
        unique_by_sha: Dict[str, str] = {}
        for item in pending:
            unique_by_sha.setdefault(item["content_sha"], item["content"])
        unique_items = sorted(unique_by_sha.items())
        computed_vectors: Dict[str, Tuple[bytes, str]] = {}
        batch_size = max(1, int(settings.batch_size))
        for start in range(0, len(unique_items), batch_size):
            batch = unique_items[start:start + batch_size]
            texts = [content for _sha, content in batch]
            out_vectors, device_label = self.embedder.encode(texts)
            stats["device"] = device_label
            for (content_sha, _content), vec in zip(batch, out_vectors):
                computed_vectors[content_sha] = (encode_vector(vec), device_label)

        # 4. Store embeddings. Identical content is computed once and reused.
        stored_new = set()
        for item in pending:
            content_sha = item["content_sha"]
            if content_sha in computed_vectors:
                blob, device_label = computed_vectors[content_sha]
                reused = content_sha in stored_new
                with vectors:
                    store_embedding(
                        vectors,
                        item["chunk_id"],
                        blob,
                        settings.dim,
                        self.embedder.model,
                        content_sha,
                        self.embedder.provider,
                        device_label,
                        reused=reused,
                    )
                if reused:
                    stats["embeddings_reused"] += 1
                else:
                    stored_new.add(content_sha)
                    stats["embeddings_computed"] += 1
                cache[content_sha] = {
                    "vector_blob": blob,
                    "dim": settings.dim,
                    "model": self.embedder.model,
                    "provider": self.embedder.provider,
                    "device": device_label,
                }
            else:
                cached = cache.get(content_sha)
                if cached is None:
                    continue
                with vectors:
                    store_embedding(
                        vectors,
                        item["chunk_id"],
                        cached["vector_blob"],
                        cached["dim"],
                        cached["model"],
                        content_sha,
                        cached["provider"],
                        cached["device"],
                        reused=True,
                    )
                stats["embeddings_reused"] += 1

        # 5. Rebuild derived edges, clusters and metadata.
        with graph:
            edge_info = rebuild_edges_and_clusters(graph)
            set_meta(graph, "model", self.embedder.model)
            set_meta(graph, "dim", str(settings.dim))
            stats["dangling_wikilinks"] = edge_info["dangling_wikilinks"]
            stats["wikilink_pairs"] = edge_info["wikilink_pairs"]
            stats["duration_s"] = round(time.time() - started, 3)
            set_meta(graph, "last_index", stats)
        return stats


def last_index_stats(store_dir: Path) -> Dict[str, Any]:
    paths = store_paths(store_dir)
    if not paths["graph"].is_file():
        return {}
    graph = open_graph(paths["graph"])
    try:
        raw = get_meta(graph, "last_index")
        return json.loads(raw) if raw else {}
    finally:
        graph.close()
