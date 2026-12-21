"""Vector search and 2-hop recall. Scoring and ranking default to GPU."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .accelerator import Accelerator, ThermalGuard
from .config import Settings, store_paths
from .embedding import MODEL_NAME, Embedder
from .graph import open_graph
from .vectors import decode_vector, fetch_vectors, open_vectors

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _query_tokens(query: str) -> List[str]:
    return [token for token in TOKEN_RE.findall(query.lower()) if token]


def lexical_scores(query: str, contents: List[str]) -> List[float]:
    """Simple, deterministic token-overlap score in [0, 1]."""
    query_tokens = set(_query_tokens(query))
    if not query_tokens:
        return [0.0] * len(contents)
    scores: List[float] = []
    for content in contents:
        doc_tokens = set(_query_tokens(content))
        if not doc_tokens:
            scores.append(0.0)
            continue
        scores.append(len(query_tokens & doc_tokens) / len(query_tokens))
    return scores


def _make_accelerator(settings: Settings) -> Accelerator:
    guard = ThermalGuard(
        enabled=settings.thermal_guard,
        pause_c=settings.thermal_pause_c,
        abort_c=settings.thermal_abort_c,
    )
    return Accelerator.create(settings.device, settings.gpu_memory_mb, guard)


def search(
    store_dir,
    query: str,
    k: int = 5,
    settings: Optional[Settings] = None,
    accelerator: Optional[Accelerator] = None,
) -> Dict[str, Any]:
    """Search the vector store. Embedding, scoring and ranking use GPU by default."""
    settings = settings or Settings()
    paths = store_paths(store_dir)
    if not paths["vectors"].is_file():
        raise FileNotFoundError(f"vector database not found: {paths['vectors']} (run index first)")

    accel = accelerator or _make_accelerator(settings)
    embedder = Embedder(dim=settings.dim, accelerator=accel)
    query_vectors, device_label = embedder.encode([query])
    query_vector = query_vectors[0]

    vectors = open_vectors(paths["vectors"])
    try:
        rows = fetch_vectors(vectors, MODEL_NAME, settings.dim)
        total = len(rows)
        if total == 0:
            return {
                "query": query,
                "k": k,
                "hits": [],
                "total_candidates": 0,
                "accelerator": accel.info.to_dict(),
                "device_used": device_label,
                "model": MODEL_NAME,
                "dim": settings.dim,
            }
        chunk_ids = [row[0] for row in rows]
        blobs = [row[4] for row in rows]
        contents = [row[3] for row in rows]

        vector_scores = accel.score(blobs, settings.dim, query_vector)
        weight = settings.lexical_weight
        if weight > 0:
            lex = lexical_scores(query, contents)
            fused = [v + weight * l for v, l in zip(vector_scores, lex)]
        else:
            lex = [0.0] * total
            fused = list(vector_scores)

        order = accel.rank(fused, chunk_ids, k)
        hits = []
        for index in order:
            chunk_id, node_id, path, content, _blob = rows[index]
            score = float(fused[index])
            if score <= 0:
                continue
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "node_id": node_id,
                    "path": path,
                    "content": content,
                    "score": round(score, 4),
                    "vector_score": round(float(vector_scores[index]), 4),
                    "lexical_score": round(float(lex[index]), 4),
                }
            )
        return {
            "query": query,
            "k": k,
            "hits": hits,
            "total_candidates": total,
            "accelerator": accel.info.to_dict(),
            "device_used": device_label,
            "model": MODEL_NAME,
            "dim": settings.dim,
        }
    finally:
        vectors.close()


def recall(
    store_dir,
    query: str,
    k: int = 5,
    settings: Optional[Settings] = None,
    accelerator: Optional[Accelerator] = None,
) -> Dict[str, Any]:
    """2-hop recall: vector search hits plus their 1-hop graph neighbours."""
    settings = settings or Settings()
    result = search(store_dir, query, k=k, settings=settings, accelerator=accelerator)
    paths = store_paths(store_dir)
    if not paths["graph"].is_file():
        return result
    graph = open_graph(paths["graph"])
    try:
        for hit in result["hits"]:
            rows = graph.execute(
                """
                SELECT e.relation, n.node_id, n.name, n.path, n.node_type
                FROM edges e
                JOIN nodes n ON n.node_id = CASE
                    WHEN e.source_id = ? THEN e.target_id ELSE e.source_id END
                WHERE e.source_id = ? OR e.target_id = ?
                ORDER BY e.relation, n.node_id
                LIMIT 20;
                """,
                (hit["node_id"], hit["node_id"], hit["node_id"]),
            ).fetchall()
            hit["neighbors"] = [
                {
                    "node_id": row["node_id"],
                    "name": row["name"],
                    "path": row["path"],
                    "node_type": row["node_type"],
                    "relation": row["relation"],
                }
                for row in rows
            ]
    finally:
        graph.close()
    return result
