"""Configuration defaults and settings for neural-link.

All values can be overridden with environment variables or command line flags.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

DEFAULT_DIM = 384
DEFAULT_BATCH_SIZE = 64
DEFAULT_GPU_MEMORY_MB = 2048
DEFAULT_CHUNK_CHARS = 800
DEFAULT_LEXICAL_WEIGHT = 0.2
DEFAULT_MAX_CHUNKS_PER_DOC = 2000

DEFAULT_EXCLUDED_DIRS = (
    ".git",
    ".obsidian",
    ".trash",
    ".neural-link",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    """Runtime settings shared by indexing, search and operations."""

    dim: int = field(default_factory=lambda: _env_int("NEURAL_LINK_DIM", DEFAULT_DIM))
    batch_size: int = field(default_factory=lambda: _env_int("NEURAL_LINK_BATCH_SIZE", DEFAULT_BATCH_SIZE))
    max_chunk_chars: int = field(
        default_factory=lambda: _env_int("NEURAL_LINK_MAX_CHUNK_CHARS", DEFAULT_CHUNK_CHARS)
    )
    lexical_weight: float = field(
        default_factory=lambda: _env_float("NEURAL_LINK_LEXICAL_WEIGHT", DEFAULT_LEXICAL_WEIGHT)
    )
    device: str = field(default_factory=lambda: os.environ.get("NEURAL_LINK_DEVICE", "auto"))
    gpu_memory_mb: int = field(
        default_factory=lambda: _env_int("NEURAL_LINK_GPU_MEM_MB", DEFAULT_GPU_MEMORY_MB)
    )
    thermal_guard: bool = field(
        default_factory=lambda: os.environ.get("NEURAL_LINK_THERMAL_GUARD", "0") == "1"
    )
    thermal_pause_c: float = field(
        default_factory=lambda: _env_float("NEURAL_LINK_THERMAL_PAUSE_C", 88.0)
    )
    thermal_abort_c: float = field(
        default_factory=lambda: _env_float("NEURAL_LINK_THERMAL_ABORT_C", 90.0)
    )
    excluded_dirs: tuple = DEFAULT_EXCLUDED_DIRS
    max_chunks_per_doc: int = DEFAULT_MAX_CHUNKS_PER_DOC

    def copy(self, **overrides) -> "Settings":
        data = dict(self.__dict__)
        data.update({k: v for k, v in overrides.items() if v is not None})
        return Settings(**data)


def store_paths(store_dir: Path) -> dict:
    """Return canonical SQLite file paths inside a store directory."""
    store_dir = Path(store_dir)
    return {
        "dir": store_dir,
        "graph": store_dir / "graph.sqlite",
        "vectors": store_dir / "vectors.sqlite",
    }


def resolve_vault(vault: Optional[str]) -> Path:
    return Path(vault).expanduser().resolve()
