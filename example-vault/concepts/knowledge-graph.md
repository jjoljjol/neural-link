---
title: Knowledge Graph
tags: [concepts, graph]
aliases: [Graph Model]
---
# Knowledge Graph

A knowledge graph stores notes as nodes and relations as edges. A local graph
for a Markdown vault is small: one node per note, one node per missing target,
and edges for links and tags.

## Node types
- file: a Markdown document in the vault.
- wiki: a wikilink target that has no matching note yet (a stub).
- tag: a label shared by several notes.

## Edges
Edges are derived data. The source of truth is the link text stored on each
file. When notes are added or removed, derived edges are rebuilt so that a
stub becomes a real link as soon as the target note appears.

See [[Wikilinks]] for parsing details and [[SQLite Storage]] for the schema.
