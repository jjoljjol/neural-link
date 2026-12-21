---
title: Incremental Indexing
tags: [systems, indexing]
---
# Incremental Indexing

An index pass scans the vault, hashes each Markdown file with SHA-256 and
compares the hash with the stored value. Unchanged files are skipped.

## Changed files
1. Parse frontmatter, tags and wikilinks.
2. Replace the document row and chunks in the vector store.
3. Reuse cached vectors for unchanged chunk content.
4. Embed only new chunk content.
5. Upsert the graph node, links and tags.

## Deleted files
When a file is missing from the vault, its document, chunks, embeddings and
graph node are removed. Edges and clusters are then rebuilt, and stubs with
no remaining links are pruned.

The watcher compares file signatures (mtime and size) and runs this same
incremental pass. See [[Chunking]], [[Embedding Cache]] and [[SQLite Storage]].
