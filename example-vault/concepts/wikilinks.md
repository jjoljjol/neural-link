---
title: Wikilinks
tags: [concepts, markdown]
---
# Wikilinks

Obsidian links notes with double brackets. Examples:

- `[[Knowledge Graph]]` links to a note by name.
- `[[Knowledge Graph|the graph]]` adds a display alias.
- `[[Knowledge Graph#Edges]]` points to a heading inside the note.

## Parsing rules
Links inside fenced code blocks or inline code are ignored. Link targets are
normalized by lowercasing and collapsing spaces, so `[[Knowledge  Graph]]`
and `[[knowledge graph]]` resolve to the same note.

A link whose target has no matching note becomes a stub node. The count of
stub nodes is the number of unresolved links. See [[Knowledge Graph]].
