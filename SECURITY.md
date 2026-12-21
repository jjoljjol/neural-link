# Security and privacy

`neural-link` runs locally. It reads Markdown files from the vault you point it
to and writes two SQLite databases into the store directory (`--db`).

- No network calls are made by the indexing, search or watcher code.
- No telemetry is collected.
- No API keys or credentials are needed.
- The built-in embedder is deterministic and works offline. If you replace it
  with a model download, that download is your own action.

## What is stored

- File paths relative to the vault.
- Document text split into chunks.
- SHA-256 hashes, modification times, titles, tags and wikilink text.
- Embedding vectors computed from chunk text.

Treat the store directory like the vault itself. If the vault contains private
notes, protect the store directory the same way.

## Reducing stored text

Do not point `--vault` at directories with secrets (`.env`, key files, password
stores). Only Markdown files under the vault are read. Use `--db` on an encrypted
disk or a restricted directory when the vault is sensitive.

## Reporting

Please report security issues privately to the repository maintainers instead of
opening a public issue with exploit details.
