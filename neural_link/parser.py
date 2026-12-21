"""Markdown parsing: frontmatter, tags, wikilinks and chunking.

The parser is deliberately small and dependency free. It supports the subset of
Obsidian syntax that matters for a local knowledge graph.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

WIKILINK_RE = re.compile(r"(?<!!)\[\[([^\[\]\n]+?)\]\]")
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
TAG_RE = re.compile(r"(?<![\w/#])#([A-Za-z][A-Za-z0-9_/-]*)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FM_LINE_RE = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")


@dataclass
class WikiLink:
    target: str
    key: str
    alias: Optional[str] = None
    heading: Optional[str] = None
    position: int = 0


@dataclass
class ParsedDoc:
    title: str
    frontmatter: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    wikilinks: List[WikiLink] = field(default_factory=list)
    headings: List[Tuple[int, str]] = field(default_factory=list)
    body: str = ""


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def split_frontmatter(text: str) -> Tuple[str, str]:
    """Split a Markdown document into (frontmatter block, body)."""
    text = text.lstrip("\ufeff")
    if text.startswith("---\n") or text.startswith("---\r\n"):
        match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n?", text, re.S)
        if match:
            return match.group(1), text[match.end():]
    return "", text


def parse_frontmatter(raw: str) -> Dict[str, Any]:
    """Parse a small YAML subset: scalars, inline lists and block lists."""
    data: Dict[str, Any] = {}
    current_key: Optional[str] = None
    for line in raw.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        stripped = line.strip()
        if stripped.startswith("- ") and line[:1] in (" ", "\t") and current_key:
            value = _unquote(stripped[2:])
            if not isinstance(data.get(current_key), list):
                data[current_key] = []
            data[current_key].append(value)
            continue
        match = FM_LINE_RE.match(line)
        if not match:
            continue
        key = match.group(1).strip()
        value = match.group(2).strip()
        current_key = key
        if value.startswith("[") and value.endswith("]"):
            data[key] = [_unquote(item) for item in value[1:-1].split(",") if item.strip()]
        elif value == "":
            data[key] = []
        else:
            data[key] = _unquote(value)
    return data


def strip_code(text: str) -> str:
    """Remove fenced code blocks and inline code so links/tags inside code are ignored."""
    out: List[str] = []
    fence: Optional[str] = None
    for line in text.splitlines():
        stripped = line.lstrip()
        if fence is None and (stripped.startswith("```") or stripped.startswith("~~~")):
            fence = stripped[:3]
            out.append("")
            continue
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            out.append("")
            continue
        out.append(line)
    return INLINE_CODE_RE.sub(" ", "\n".join(out))


def normalize_target_key(target: str) -> str:
    """Normalize a wikilink target for matching against note names."""
    key = target.strip().lower()
    if key.endswith(".md"):
        key = key[:-3]
    key = key.replace("\\", "/")
    if "/" in key:
        key = key.rsplit("/", 1)[-1]
    return " ".join(key.split())


def parse_wikilinks(text: str) -> List[WikiLink]:
    """Extract wikilinks from code-stripped text. Skips embeds (![[...]])."""
    links: List[WikiLink] = []
    for match in WIKILINK_RE.finditer(text):
        inner = match.group(1).strip()
        if not inner:
            continue
        target_part = inner
        alias: Optional[str] = None
        if "|" in inner:
            target_part, alias_raw = inner.split("|", 1)
            alias = alias_raw.strip() or None
        heading: Optional[str] = None
        if "#" in target_part:
            target_part, heading_raw = target_part.split("#", 1)
            heading = heading_raw.strip() or None
        target = target_part.strip()
        if not target:
            continue
        links.append(
            WikiLink(
                target=target,
                key=normalize_target_key(target),
                alias=alias,
                heading=heading,
                position=match.start(),
            )
        )
    return links


def parse_tags(text: str, frontmatter: Dict[str, Any]) -> List[str]:
    """Collect tags from frontmatter and inline #tags. Returns sorted unique tags."""
    raw_tags: List[str] = []
    fm_tags = frontmatter.get("tags")
    if isinstance(fm_tags, str):
        raw_tags.extend(part for part in re.split(r"[,\s]+", fm_tags) if part)
    elif isinstance(fm_tags, list):
        raw_tags.extend(str(item) for item in fm_tags if str(item).strip())

    for line in text.splitlines():
        if HEADING_RE.match(line):
            continue
        raw_tags.extend(TAG_RE.findall(line))

    cleaned = set()
    for tag in raw_tags:
        tag = str(tag).strip().lstrip("#").lower()
        if tag:
            cleaned.add(tag)
    return sorted(cleaned)


def parse_markdown(text: str) -> ParsedDoc:
    """Parse one Markdown document."""
    raw_fm, body = split_frontmatter(text)
    frontmatter = parse_frontmatter(raw_fm)
    stripped = strip_code(body)

    headings: List[Tuple[int, str]] = []
    for line in body.splitlines():
        match = HEADING_RE.match(line)
        if match:
            headings.append((len(match.group(1)), match.group(2).strip()))

    title = None
    if isinstance(frontmatter.get("title"), str) and frontmatter["title"].strip():
        title = frontmatter["title"].strip()
    if not title:
        for level, heading in headings:
            if level == 1:
                title = heading
                break
    if not title:
        title = ""

    return ParsedDoc(
        title=title,
        frontmatter=frontmatter,
        tags=parse_tags(stripped, frontmatter),
        wikilinks=parse_wikilinks(stripped),
        headings=headings,
        body=body,
    )


def _split_long_block(block: str, max_chars: int) -> List[str]:
    """Split an oversized paragraph on sentence boundaries, then on whitespace."""
    pieces: List[str] = []
    current = ""
    for sentence in SENTENCE_SPLIT_RE.split(block):
        sentence = sentence.strip()
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            pieces.append(current)
            current = ""
        if len(sentence) <= max_chars:
            current = sentence
            continue
        # Hard split very long sentences on whitespace, then on raw characters.
        words = sentence.split()
        buf = ""
        for word in words:
            candidate = f"{buf} {word}".strip() if buf else word
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                if buf:
                    pieces.append(buf)
                while len(word) > max_chars:
                    pieces.append(word[:max_chars])
                    word = word[max_chars:]
                buf = word
        if buf:
            current = buf
    if current:
        pieces.append(current)
    return pieces


def chunk_text(body: str, max_chars: int = 800) -> List[str]:
    """Split Markdown body into deterministic chunks of at most ``max_chars``.

    Chunks are built from heading/paragraph blocks. The output depends only on
    the input text, so re-indexing the same content produces the same chunk IDs.
    """
    body = body.strip()
    if not body:
        return []
    if max_chars < 64:
        max_chars = 64

    blocks: List[str] = []
    for raw_block in re.split(r"\n\s*\n", body):
        block = raw_block.strip()
        if not block:
            continue
        if len(block) <= max_chars:
            blocks.append(block)
        else:
            blocks.extend(_split_long_block(block, max_chars))

    chunks: List[str] = []
    current = ""
    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = block
    if current:
        chunks.append(current)
    return chunks
