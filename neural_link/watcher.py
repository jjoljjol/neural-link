"""Incremental watcher / keeper.

Watches a vault for added, modified and deleted Markdown files and runs the
incremental indexer. Uses watchdog when installed, otherwise polling.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from .config import Settings
from .indexer import VaultIndexer

logger = logging.getLogger("neural_link.watcher")


def vault_signature(vault: Path, excluded_dirs: Tuple[str, ...]) -> Dict[str, Tuple[int, int]]:
    """Return rel path -> (mtime_ns, size) for Markdown files in the vault."""
    vault = Path(vault)
    excluded = set(excluded_dirs)
    signature: Dict[str, Tuple[int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(vault):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded)
        for filename in sorted(filenames):
            if not filename.lower().endswith(".md"):
                continue
            full = Path(dirpath) / filename
            try:
                st = full.stat()
            except OSError:
                continue
            rel = full.relative_to(vault).as_posix()
            signature[rel] = (st.st_mtime_ns, st.st_size)
    return signature


def changed_paths(
    old: Dict[str, Tuple[int, int]], new: Dict[str, Tuple[int, int]]
) -> Dict[str, list]:
    """Compare two vault signatures and return added/modified/deleted paths."""
    added = sorted(path for path in new if path not in old)
    deleted = sorted(path for path in old if path not in new)
    modified = sorted(path for path in new if path in old and old[path] != new[path])
    return {"added": added, "modified": modified, "deleted": deleted}


def watch(
    vault: Path,
    store_dir: Path,
    settings: Optional[Settings] = None,
    interval: float = 1.0,
    debounce: float = 0.5,
    max_cycles: Optional[int] = None,
    stop_event: Optional[threading.Event] = None,
    on_cycle: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run the incremental keeper loop.

    The first cycle performs an index pass. Later cycles run only when the vault
    signature changes. Returns summary counts when stopped.
    """
    settings = settings or Settings()
    vault = Path(vault).resolve()
    indexer = VaultIndexer(vault, store_dir, settings)
    stop_event = stop_event or threading.Event()
    summary = {"cycles": 0, "index_runs": 0, "changes": []}

    initial = indexer.run(full=False)
    signature = vault_signature(vault, settings.excluded_dirs)
    summary["cycles"] += 1
    summary["index_runs"] += 1
    if on_cycle:
        on_cycle({"reason": "startup", "stats": initial})
    last_change_at = 0.0

    cycles = 0
    while not stop_event.is_set():
        if max_cycles is not None and cycles >= max_cycles:
            break
        cycles += 1
        time.sleep(max(0.01, interval))
        current = vault_signature(vault, settings.excluded_dirs)
        diff = changed_paths(signature, current)
        if not any(diff.values()):
            last_change_at = 0.0
            continue
        now = time.monotonic()
        if last_change_at and now - last_change_at < debounce:
            last_change_at = now
            signature = current
            continue
        last_change_at = now
        signature = current
        stats = indexer.run(full=False)
        summary["cycles"] += 1
        summary["index_runs"] += 1
        summary["changes"].append(diff)
        if on_cycle:
            on_cycle({"reason": "change", "changes": diff, "stats": stats})
        if max_cycles is not None and summary["index_runs"] >= max_cycles:
            break
    return summary


def watch_watchdog(
    vault: Path,
    store_dir: Path,
    settings: Optional[Settings] = None,
    debounce: float = 0.5,
    max_events: Optional[int] = None,
    stop_event: Optional[threading.Event] = None,
    on_cycle: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Event-driven keeper using watchdog if available, otherwise polling."""
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except Exception:
        logger.info("watchdog is not installed; using polling mode")
        return watch(vault, store_dir, settings, max_cycles=max_events, stop_event=stop_event, on_cycle=on_cycle)

    settings = settings or Settings()
    vault = Path(vault).resolve()
    indexer = VaultIndexer(vault, store_dir, settings)
    stop_event = stop_event or threading.Event()
    excluded = set(settings.excluded_dirs)

    class Handler(FileSystemEventHandler):
        def __init__(self) -> None:
            super().__init__()
            self.dirty = threading.Event()

        def _mark(self, path: str) -> None:
            candidate = Path(path)
            if any(part in excluded for part in candidate.parts):
                return
            if candidate.suffix.lower() == ".md" or candidate.is_dir():
                self.dirty.set()

        def on_created(self, event) -> None:
            self._mark(event.src_path)

        def on_modified(self, event) -> None:
            self._mark(event.src_path)

        def on_deleted(self, event) -> None:
            self._mark(event.src_path)

        def on_moved(self, event) -> None:
            self._mark(event.src_path)
            self._mark(event.dest_path)

    handler = Handler()
    observer = Observer()
    observer.schedule(handler, str(vault), recursive=True)
    observer.start()

    summary = {"index_runs": 0, "events": 0}
    try:
        initial = indexer.run(full=False)
        summary["index_runs"] += 1
        if on_cycle:
            on_cycle({"reason": "startup", "stats": initial})
        while not stop_event.is_set():
            if max_events is not None and summary["events"] >= max_events:
                break
            if not handler.dirty.wait(timeout=0.2):
                continue
            time.sleep(max(0.01, debounce))
            handler.dirty.clear()
            stats = indexer.run(full=False)
            summary["index_runs"] += 1
            summary["events"] += 1
            if on_cycle:
                on_cycle({"reason": "event", "stats": stats})
    finally:
        observer.stop()
        observer.join()
    return summary
