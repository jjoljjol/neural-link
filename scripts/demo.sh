#!/usr/bin/env bash
set -euo pipefail

# Demo: index the sample vault, show status, search and recall.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STORE="${TMPDIR:-/tmp}/neural-link-demo-store"

rm -rf "$STORE"
python3 -m neural_link index --vault "$ROOT/example-vault" --db "$STORE" --json
python3 -m neural_link status --db "$STORE"
python3 -m neural_link search "how does cosine similarity rank vectors" --db "$STORE" -k 3 --json
python3 -m neural_link recall "incremental indexing and deletion" --db "$STORE" -k 3
python3 -m neural_link metrics --db "$STORE" --json
python3 -m neural_link db-guard --db "$STORE" --json
