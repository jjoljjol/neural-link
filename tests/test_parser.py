from neural_link.parser import (
    chunk_text,
    normalize_target_key,
    parse_frontmatter,
    parse_markdown,
    split_frontmatter,
)


def test_frontmatter_and_title():
    doc = parse_markdown(
        "---\n"
        "title: Sample Note\n"
        "tags: [alpha, beta]\n"
        "aliases:\n"
        "  - First Alias\n"
        "---\n"
        "# Heading\n\nBody text with #inline-tag.\n"
    )
    assert doc.title == "Sample Note"
    assert doc.frontmatter["tags"] == ["alpha", "beta"]
    assert doc.frontmatter["aliases"] == ["First Alias"]
    assert doc.tags == ["alpha", "beta", "inline-tag"]
    assert doc.headings == [(1, "Heading")]


def test_title_falls_back_to_first_h1_then_empty():
    doc = parse_markdown("# Only Heading\n\ntext\n")
    assert doc.title == "Only Heading"
    doc = parse_markdown("no heading here\n")
    assert doc.title == ""


def test_wikilinks_aliases_and_headings():
    doc = parse_markdown(
        "See [[Target|Alias]] and [[Other#Section]].\n"
        "Inline `[[CodeLink]]` is ignored.\n"
        "```\n[[FenceLink]]\n```\n"
        "![[image.png]] is an embed and is ignored.\n"
    )
    assert [link.target for link in doc.wikilinks] == ["Target", "Other"]
    assert doc.wikilinks[0].alias == "Alias"
    assert doc.wikilinks[1].heading == "Section"
    assert normalize_target_key("  Target Note  ") == "target note"
    assert normalize_target_key("Folder/Note.md") == "note"


def test_chunking_is_deterministic_and_bounded():
    body = "\n\n".join(f"Paragraph {i}. " + ("word " * 20) for i in range(6))
    first = chunk_text(body, max_chars=200)
    second = chunk_text(body, max_chars=200)
    assert first == second
    assert len(first) >= 3
    assert all(len(chunk) <= 200 for chunk in first)
    assert chunk_text("", 200) == []


def test_long_sentence_split():
    body = "This is one very long sentence. " * 40
    chunks = chunk_text(body, max_chars=120)
    assert all(len(chunk) <= 120 for chunk in chunks)
    assert " ".join(chunks).split() == body.split()
