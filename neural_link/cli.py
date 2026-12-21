"""Command line interface for neural-link."""
from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path
from typing import Any, List, Optional

from . import __version__
from .accelerator import Accelerator, detect_device
from .config import Settings, store_paths
from .graph import GRAPH_SCHEMA_VERSION, get_meta, graph_metrics, open_graph
from .indexer import VaultIndexer, last_index_stats
from .ops import checkpoint, db_guard, metrics, prune_orphans
from .search import recall, search
from .vectors import VECTORS_SCHEMA_VERSION, open_vectors, vector_metrics
from .watcher import watch, watch_watchdog


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--vault", default=".", help="path to the Markdown vault (default: .)")
    parser.add_argument("--db", default=".neural-link", help="store directory (default: .neural-link)")
    parser.add_argument("--json", action="store_true", help="emit JSON output")


def _add_compute(parser: argparse.ArgumentParser, include_batch: bool = False) -> None:
    parser.add_argument(
        "--device",
        default=None,
        help="compute device: auto (default), gpu/cuda, or cpu",
    )
    parser.add_argument("--gpu-memory-mb", type=int, default=None, help="GPU memory budget in MB")
    parser.add_argument("--thermal-guard", action="store_true", help="enable temperature guard")
    parser.add_argument("--pause-c", type=float, default=None, help="pause temperature in C (default 88)")
    parser.add_argument("--abort-c", type=float, default=None, help="abort temperature in C (default 90)")
    if include_batch:
        parser.add_argument("--batch-size", type=int, default=None, help="embedding batch size")


def _settings_from_args(args: argparse.Namespace) -> Settings:
    overrides = {}
    if getattr(args, "device", None):
        overrides["device"] = args.device
    if getattr(args, "gpu_memory_mb", None):
        overrides["gpu_memory_mb"] = args.gpu_memory_mb
    if getattr(args, "batch_size", None):
        overrides["batch_size"] = args.batch_size
    if getattr(args, "thermal_guard", False):
        overrides["thermal_guard"] = True
    if getattr(args, "pause_c", None) is not None:
        overrides["thermal_pause_c"] = args.pause_c
    if getattr(args, "abort_c", None) is not None:
        overrides["thermal_abort_c"] = args.abort_c
    return Settings(**overrides)


def _print(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False))
    else:
        print(payload)


def _render_index(stats: dict) -> str:
    lines = [
        f"mode: {stats.get('mode')}",
        f"files: scanned={stats.get('files_scanned')} indexed={stats.get('files_indexed')} "
        f"unchanged={stats.get('files_unchanged')} deleted={stats.get('files_deleted')}",
        f"chunks written: {stats.get('chunks_written')}",
        f"embeddings: computed={stats.get('embeddings_computed')} reused={stats.get('embeddings_reused')}",
        f"wikilinks: {stats.get('wikilinks')}  tags: {stats.get('tags')}",
        f"device: {stats.get('device')}",
    ]
    return "\n".join(lines)


def _render_search(result: dict) -> str:
    lines = [
        f"query: {result.get('query')}",
        f"candidates: {result.get('total_candidates')}  device: {result.get('device_used')}",
    ]
    for index, hit in enumerate(result.get("hits", []), start=1):
        lines.append(
            f"{index}. [{hit['score']:.4f}] {hit['path']}  ({hit['chunk_id']})"
        )
        snippet = hit["content"].replace("\n", " ")[:120]
        lines.append(f"   {snippet}")
        for neighbor in hit.get("neighbors", [])[:5]:
            lines.append(f"   -> {neighbor['relation']} {neighbor['node_id']}")
    if not result.get("hits"):
        lines.append("no hits")
    return "\n".join(lines)


def cmd_index(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    indexer = VaultIndexer(Path(args.vault), Path(args.db), settings)
    stats = indexer.run(full=bool(getattr(args, "full", False)))
    _print(stats, args.json) if args.json else print(_render_index(stats))
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    indexer = VaultIndexer(Path(args.vault), Path(args.db), settings)
    stats = indexer.run(full=False)
    _print(stats, args.json) if args.json else print(_render_index(stats))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    store_dir = Path(args.db)
    paths = store_paths(store_dir)
    payload: dict = {
        "version": __version__,
        "store": str(store_dir),
        "graph_db_exists": paths["graph"].is_file(),
        "vectors_db_exists": paths["vectors"].is_file(),
        "graph_schema_version": None,
        "vectors_schema_version": None,
        "device": detect_device().to_dict(),
        "last_index": last_index_stats(store_dir),
    }
    if paths["graph"].is_file():
        graph = open_graph(paths["graph"])
        try:
            payload["graph_schema_version"] = graph.execute("PRAGMA user_version;").fetchone()[0]
            payload["graph"] = graph_metrics(graph)
            payload["model"] = get_meta(graph, "model")
            payload["dim"] = int(get_meta(graph, "dim") or 0) or None
        finally:
            graph.close()
    if paths["vectors"].is_file():
        vectors = open_vectors(paths["vectors"])
        try:
            payload["vectors_schema_version"] = vectors.execute("PRAGMA user_version;").fetchone()[0]
            payload["vectors"] = vector_metrics(vectors)
        finally:
            vectors.close()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        lines = [
            f"neural-link {__version__}",
            f"store: {store_dir}",
            f"graph: nodes={payload.get('graph', {}).get('nodes', 0)} "
            f"edges={payload.get('graph', {}).get('edges', 0)} "
            f"clusters={payload.get('graph', {}).get('clusters', 0)} "
            f"dangling_wikilinks={payload.get('graph', {}).get('stub_wikilinks', 0)}",
            f"vectors: documents={payload.get('vectors', {}).get('documents', 0)} "
            f"chunks={payload.get('vectors', {}).get('chunks', 0)} "
            f"embeddings={payload.get('vectors', {}).get('embeddings', 0)} "
            f"model={payload.get('model')} dim={payload.get('dim')}",
            f"device: {payload['device']['device']} ({payload['device']['reason'] or payload['device']['name']})",
        ]
        print("\n".join(lines))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    result = search(Path(args.db), args.query, k=args.k, settings=settings)
    _print(result, args.json) if args.json else print(_render_search(result))
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    result = recall(Path(args.db), args.query, k=args.k, settings=settings)
    _print(result, args.json) if args.json else print(_render_search(result))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    stop_event = threading.Event()

    def handle_signal(_signum, _frame):
        stop_event.set()

    import signal

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    def on_cycle(payload: dict) -> None:
        if args.json:
            print(json.dumps(payload, ensure_ascii=False), flush=True)
        else:
            print(
                f"[{payload.get('reason')}] indexed={payload['stats'].get('files_indexed')} "
                f"deleted={payload['stats'].get('files_deleted')} "
                f"computed={payload['stats'].get('embeddings_computed')} "
                f"reused={payload['stats'].get('embeddings_reused')}",
                flush=True,
            )

    if args.use_watchdog:
        summary = watch_watchdog(
            Path(args.vault),
            Path(args.db),
            settings,
            debounce=args.debounce,
            max_events=args.max_cycles,
            stop_event=stop_event,
            on_cycle=on_cycle,
        )
    else:
        summary = watch(
            Path(args.vault),
            Path(args.db),
            settings,
            interval=args.interval,
            debounce=args.debounce,
            max_cycles=args.max_cycles,
            stop_event=stop_event,
            on_cycle=on_cycle,
        )
    if args.json and args.max_cycles is not None:
        print(json.dumps(summary, ensure_ascii=False))
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    payload = metrics(Path(args.db))
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        graph = payload.get("graph", {})
        vectors = payload.get("vectors", {})
        print(
            f"nodes={graph.get('nodes', 0)} edges={graph.get('edges', 0)} "
            f"clusters={graph.get('clusters', 0)} orphan_file_nodes={graph.get('orphan_file_nodes', 0)} "
            f"stub_wikilinks={graph.get('stub_wikilinks', 0)}"
        )
        print(
            f"documents={vectors.get('documents', 0)} chunks={vectors.get('chunks', 0)} "
            f"embeddings={vectors.get('embeddings', 0)} "
            f"duplicate_chunk_contents={vectors.get('duplicate_chunk_contents', 0)} "
            f"reused_embeddings={vectors.get('reused_embeddings', 0)}"
        )
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    payload = prune_orphans(Path(args.db))
    _print(payload, args.json) if args.json else print(payload)
    return 0


def cmd_checkpoint(args: argparse.Namespace) -> int:
    payload = checkpoint(Path(args.db), mode=args.mode)
    _print(payload, args.json) if args.json else print(payload)
    return 0


def cmd_db_guard(args: argparse.Namespace) -> int:
    payload = db_guard(Path(args.db))
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("ok" if payload["ok"] else "FAILED")
        for error in payload["errors"]:
            print(f"- {error}")
    return 0 if payload["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neural-link",
        description="Local knowledge graph and vector search engine for Markdown vaults.",
    )
    parser.add_argument("--version", action="version", version=f"neural-link {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="index a vault (incremental unless --full)")
    _add_common(p)
    _add_compute(p, include_batch=True)
    p.add_argument("--full", action="store_true", help="rebuild the entire store")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("update", help="incremental update of changed and deleted files")
    _add_common(p)
    _add_compute(p, include_batch=True)
    p.set_defaults(func=cmd_update)

    p = sub.add_parser("status", help="show store status")
    _add_common(p)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("search", help="vector search (GPU by default)")
    _add_common(p)
    _add_compute(p)
    p.add_argument("query")
    p.add_argument("-k", "--top-k", dest="k", type=int, default=5, help="number of hits")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("recall", help="2-hop recall: vector hits plus graph neighbours")
    _add_common(p)
    _add_compute(p)
    p.add_argument("query")
    p.add_argument("-k", "--top-k", dest="k", type=int, default=5, help="number of hits")
    p.set_defaults(func=cmd_recall)

    p = sub.add_parser("watch", help="keep a vault index up to date")
    _add_common(p)
    _add_compute(p, include_batch=True)
    p.add_argument("--interval", type=float, default=1.0, help="polling interval in seconds")
    p.add_argument("--debounce", type=float, default=0.5, help="debounce window in seconds")
    p.add_argument("--watchdog", dest="use_watchdog", action="store_true",
                   help="use event-driven watchdog instead of polling")
    p.add_argument("--max-cycles", type=int, default=None, help="stop after N cycles (testing)")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("metrics", help="show operational metrics")
    _add_common(p)
    p.set_defaults(func=cmd_metrics)

    p = sub.add_parser("prune-orphans", help="remove orphan stubs, tags, edges and stale chunks")
    _add_common(p)
    p.set_defaults(func=cmd_prune)

    p = sub.add_parser("db-guard", help="check SQLite integrity, foreign keys and schema versions")
    _add_common(p)
    p.set_defaults(func=cmd_db_guard)

    p = sub.add_parser("checkpoint", help="checkpoint SQLite WAL files for graph and vector stores")
    _add_common(p)
    p.add_argument(
        "--mode",
        default="PASSIVE",
        choices=["PASSIVE", "FULL", "RESTART", "TRUNCATE"],
        help="SQLite wal_checkpoint mode (default: PASSIVE)",
    )
    p.set_defaults(func=cmd_checkpoint)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
