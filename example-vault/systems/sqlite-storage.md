---
title: SQLite Storage
tags: [systems, database]
---
# SQLite Storage

The store directory holds two SQLite databases in WAL mode.

## graph.sqlite
- nodes: notes, stub link targets and tags.
- edges: wikilink and tag relations, rebuilt from links.
- links and file_tags: raw link and tag records per note.
- clusters: connected components of the wikilink graph.
- meta: schema version and model information.

## vectors.sqlite
- documents: path, title, tags, SHA-256, mtime and size.
- chunks: chunk text and content hashes.
- embeddings: float32 vector blobs with model name and device provenance.
- meta: schema version.

Both databases use `PRAGMA user_version` for migrations. See
[[Incremental Indexing]] and [[Knowledge Graph]].
