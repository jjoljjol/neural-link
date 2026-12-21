import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural_link.config import Settings  # noqa: E402
from neural_link.indexer import VaultIndexer  # noqa: E402

SAMPLE_VAULT = ROOT / "example-vault"


@pytest.fixture
def sample_vault() -> Path:
    return SAMPLE_VAULT


@pytest.fixture
def make_vault(tmp_path):
    def _make(files: dict) -> Path:
        vault = tmp_path / "vault"
        vault.mkdir(parents=True, exist_ok=True)
        for rel, text in files.items():
            path = vault / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return vault

    return _make


@pytest.fixture
def offline_settings() -> Settings:
    return Settings(device="cpu", batch_size=8)


def build_index(vault: Path, store: Path, settings=None):
    settings = settings or Settings(device="cpu")
    indexer = VaultIndexer(vault, store, settings)
    return indexer.run(full=True)
