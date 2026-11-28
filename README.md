# cross-memory

Cross-conversation memory MCP server using SQLite (`WAL` + `FTS5` + `sqlite-vec`), labeled vector clusters, and Markdown files with `agente` frontmatter.

## Features

- **Dual-write persistence**: Saves every memory simultaneously to a local SQLite database (with FTS5 full-text search and `sqlite-vec` vector embeddings) and a structured Markdown file with `agente` and `cluster` frontmatter.
- **Labeled vector clusters**: Organize and filter memories by `cluster_label` (e.g., `links de internet`, `decisoes`, `comandos`).
- **Hybrid search**: Combines FTS5 keyword matching with local ONNX embeddings (`BAAI/bge-small-en-v1.5` via `fastembed`, 384 dimensions).
- **MCP stdio server**: Exposes `memory_save`, `memory_search`, and `memory_list_clusters` tools over stdio.

## Requirements

- Python `>=3.11,<3.14`
- `uv` (recommended) or `pip`

## Installation

```bash
uv sync
```

## Usage

### Run the MCP server

```bash
uv run cross-memory-mcp
```

By default, data is stored in `~/.cross-memory` (or the path set in `CROSS_MEMORY_DIR`). You can also pass `--data-dir`:

```bash
uv run cross-memory-mcp --data-dir /path/to/data
```

### MCP Tools

- `memory_save(agente, cluster_label, vector_text, payload_kv=None, workspace="")` — Save a memory to Markdown and SQLite + vector index.
- `memory_search(query, cluster_label=None, limit=5)` — Hybrid FTS5 + vector search across labeled clusters.
- `memory_list_clusters()` — List all labeled clusters and their item counts.

## Testing

```bash
uv run python tests/test_core.py
```
