# neural-link

A local knowledge graph and vector search engine for Obsidian-style Markdown
vaults. It reads your notes, builds a link graph and a vector index in two
SQLite files, and searches them locally. No cloud service, no telemetry and no
model download are needed.

- Write path on CPU: Markdown parsing, wikilink extraction, SQLite writes.
- Read path on GPU by default: embedding, vector scoring and ranking.
- Falls back to CPU when no GPU is available or a GPU call fails.
- Works offline with a deterministic built-in embedder.
- License: Apache-2.0.

## Architecture

```
vault/*.md
   |
   |  CPU: scan, parse frontmatter/tags/wikilinks, chunk text
   v
+---------------------+        +------------------------+
| graph.sqlite        |        | vectors.sqlite         |
| nodes, edges,       |        | documents, chunks,     |
| clusters, links,    |        | embeddings, meta       |
| file_tags, meta     |        |                        |
+---------------------+        +------------------------+
        |                               |
        |  CPU: SQLite queries          |  SQLite -> device memory
        v                               v
 graph neighbours  <----  ranking (GPU)  <----  scoring (GPU)
        |                               ^
        +---------- recall / search ----+
```

### Components

| Part | Files | Role |
| :--- | :--- | :--- |
| Parser | `neural_link/parser.py` | Frontmatter, tags, headings, wikilinks (aliases, headings, code fences), deterministic chunking |
| Graph store | `neural_link/graph.py` | SQLite `nodes`, `edges`, `clusters`, `links`, `file_tags`; schema migration; edge and cluster rebuild |
| Vector store | `neural_link/vectors.py` | SQLite `documents`, `chunks`, `embeddings`; schema migration; float32 vector blobs |
| Embedder | `neural_link/embedding.py` | Deterministic hashed embeddings; torch batch path on GPU, pure Python path on CPU |
| Accelerator | `neural_link/accelerator.py` | Device selection, GPU slab scoring, GPU ranking, CPU fallback, optional thermal guard |
| Indexer | `neural_link/indexer.py` | Incremental scan by size/mtime fast skip and SHA-256 verification, deletion cleanup, embedding cache reuse |
| Search | `neural_link/search.py` | Vector search with lexical blend; 2-hop recall with graph neighbours |
| Watcher | `neural_link/watcher.py` | Keeps the index current: polling, or event-driven with `watchdog` |
| Ops | `neural_link/ops.py` | Metrics, orphan pruner, WAL checkpoint, database guard (integrity, foreign keys, schema versions) |
| CLI | `neural_link/cli.py` | `index`, `update`, `status`, `search`, `recall`, `watch`, `metrics`, `prune-orphans`, `db-guard`, `checkpoint` |

## Install

Requirements: Python 3.10 or newer. The core has no third-party dependencies.

```bash
git clone <your-fork-url> neural-link
cd neural-link
python3 -m pip install -e .
```

Or run directly without installing:

```bash
python3 -m neural_link index --vault ./example-vault --db ./.neural-link
```

Optional extras:

```bash
# GPU acceleration (pick the PyTorch build for your GPU, see below)
python3 -m pip install torch

# Event-driven watcher instead of polling
python3 -m pip install watchdog
```

## GPU setup

GPU is used by default for embedding, vector scoring and ranking when PyTorch
reports a device. The code uses the generic `torch.cuda` device API, which
works for both ROCm and CUDA builds. There is no CUDA-only code.

### AMD Radeon 8060S / ROCm gfx1150 (primary target)

This project is developed and tested on an AMD Radeon 8060S integrated GPU
with ROCm on gfx1150 (`device-gfx1150` is the PyTorch build target used for
this setup).

1. Install a ROCm PyTorch wheel that supports gfx1150. Use the index URL that
   matches your ROCm version, for example:

   ```bash
   python3 -m pip install torch --index-url https://download.pytorch.org/whl/rocm6.4
   ```

   If no prebuilt wheel covers gfx1150 on your system, build or select a
   wheel with `PYTORCH_ROCM_ARCH=gfx1150`.

2. Check that PyTorch sees the GPU:

   ```bash
   python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.version.hip)"
   ```

3. Confirm what neural-link sees:

   ```bash
   python3 -m neural_link status --db ./.neural-link
   # device: cuda (AMD Radeon 8060S Graphics)
   ```

### NVIDIA CUDA

Install the CUDA build of PyTorch from the official index URL for your CUDA
version. The same commands and flags apply.

### Device and memory options

```bash
# Force CPU
neural-link search "query" --device cpu

# Limit the GPU memory budget for score slabs (default 2048 MB)
neural-link search "query" --gpu-memory-mb 512

# Embedding batch size (default 64)
neural-link index --vault ./example-vault --batch-size 128
```

Environment variables: `NEURAL_LINK_DEVICE`, `NEURAL_LINK_GPU_MEM_MB`,
`NEURAL_LINK_BATCH_SIZE`, `NEURAL_LINK_DIM`, `NEURAL_LINK_LEXICAL_WEIGHT`.
On a large integrated-memory machine (for example 128 GB unified memory),
raise `--gpu-memory-mb` to keep more of the index in device memory. On a small
GPU, lower it: vectors are streamed in slabs that fit the budget.

### What is actually faster on GPU

GPU acceleration helps most when there is enough data to amortize data
transfer. Be clear about the split:

| Step | Device | Expected benefit |
| :--- | :--- | :--- |
| Markdown scan, parsing, chunking | CPU | Not a GPU workload |
| SQLite reads and writes | CPU | Not a GPU workload |
| Embedding feature extraction (tokenizing, hashing) | CPU | Not a GPU workload |
| Embedding accumulation and normalization | GPU | Helps with large batches; for small batches transfer can cost more than it saves |
| Vector scoring over all stored chunks | GPU | Largest gain on large stores; a matrix-vector product over thousands of rows |
| Ranking and top-k selection | GPU | Moderate gain; the sort is small compared with scoring |
| Graph neighbour lookup | CPU | SQLite work |

The built-in embedder is a hashed bag-of-features model. It is fast and fully
offline, but it is lexical, not semantic. GPU speedups for embedding are
therefore modest compared with a transformer model. Scoring and ranking scale
better with the number of chunks.

### Optional thermal guard

Long GPU runs can heat a laptop. The guard is optional and off by default.

```bash
neural-link index --vault ./example-vault --thermal-guard
neural-link search "query" --thermal-guard --pause-c 88 --abort-c 90
```

- At 88 C (default pause threshold) work pauses until the sensor drops below it.
- At 90 C (default abort threshold) the run stops with an error.
- Reads CPU package (`k10temp`) and GPU edge (`amdgpu`) sensors, and falls back
  to all hwmon sensors when neither exists. If no sensor is readable, the guard
  returns without blocking.
- During indexing, the guard is checked at most every 10 files or every 2
  seconds, and before each embedding batch.
- Without `--thermal-guard` (or `NEURAL_LINK_THERMAL_GUARD=1`), no sensor is
  read and normal behavior is unchanged.

## Usage

Common options on every command: `--vault PATH`, `--db DIR`, `--json`.

```bash
# 1. Build or update the index (incremental; --full rebuilds everything)
neural-link index --vault ./example-vault --db ./.neural-link

# 2. Status of store, schema and device
neural-link status --db ./.neural-link

# 3. Vector search (GPU by default)
neural-link search "how cosine similarity ranks vectors" --db ./.neural-link -k 3 --json

# 4. Recall: search hits plus 1-hop graph neighbours
neural-link recall "incremental indexing and deletion" --db ./.neural-link -k 3

# 5. Incremental update after edits or deletions
neural-link update --vault ./example-vault --db ./.neural-link --json

# 6. Keep the index current (polling)
neural-link watch --vault ./example-vault --db ./.neural-link

# With watchdog installed, use events instead of polling
neural-link watch --vault ./example-vault --db ./.neural-link --watchdog

# 7. Operations
neural-link metrics --db ./.neural-link --json
neural-link prune-orphans --db ./.neural-link --json
neural-link db-guard --db ./.neural-link
neural-link checkpoint --db ./.neural-link --mode PASSIVE --json
```

### JSON output

Every command accepts `--json`. Search output contains `query`, `hits`,
`total_candidates`, `device_used` and `accelerator`. Each hit has `chunk_id`,
`node_id`, `path`, `content`, `score`, `vector_score` and `lexical_score`.

### Store layout

`--db` is a directory (default `.neural-link`) with two SQLite databases:

- `graph.sqlite`: `nodes`, `edges`, `clusters`, `links`, `file_tags`, `meta`
- `vectors.sqlite`: `documents`, `chunks`, `embeddings`, `meta`

Schema versions are stored in `PRAGMA user_version`. Opening a database with
a newer schema version fails instead of corrupting data.

## Sample vault

`example-vault/` contains 16 short, original notes about local knowledge
tools. They are written for this project and use no third-party text. Run the
demo:

```bash
bash scripts/demo.sh
```

It indexes the sample vault into a temporary directory, prints status, runs a
search and a recall, then prints metrics and the database guard result.

## Tests

```bash
python3 -m pytest -q
```

Coverage includes parser and wikilink behavior, incremental updates,
deletions, embedding cache reuse, search reproducibility, SQLite schema and
migrations, CLI commands, the watcher, thermal guard logic, CPU/GPU vector and
score parity (skipped when no GPU is present), and memory-budget slab scoring.

## Limits

- The built-in embedder is lexical (hashed words and character trigrams), not
  a semantic transformer. It matches shared terms, not synonyms.
- Clustering uses connected components of wikilink edges. It does not run
  community detection or label propagation.
- Watcher polling compares file modification time and size. Incremental
  indexing also checks the SHA-256 hash, so a change with an unchanged mtime
  is still picked up on the next `index` or `update` run.
- Markdown support is a subset: frontmatter scalars/lists, headings, tags,
  wikilinks. Embeds (`![[...]]`) and links inside code are ignored.
- Links are resolved by note name, title, alias or relative path. Ambiguous
  duplicate names resolve to the first path in sorted order.
- `db-guard` checks integrity and schema, not content correctness.

## Security

See [SECURITY.md](SECURITY.md). In short: the tool runs locally, makes no
network calls, stores paths, text chunks and vectors in the store directory,
and never needs credentials. Treat the store directory like the vault itself.

## License

Apache-2.0. See [LICENSE](LICENSE).
