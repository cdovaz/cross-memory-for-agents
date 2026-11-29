# cross-memory

Cross-conversation memory MCP server using SQLite (`WAL` + `FTS5` + `sqlite-vec`), labeled vector clusters, Markdown files with `agente` frontmatter, automated lifecycle hooks, and agent observability.

## Features

- **Dual-write persistence**: Saves every memory simultaneously to a local SQLite database (with FTS5 full-text search and `sqlite-vec` vector embeddings) and a structured Markdown file with `agente` and `cluster` frontmatter.
- **Labeled vector clusters**: Organize and filter memories by `cluster_label` (e.g., `links de internet`, `decisoes`, `comandos`, `handoffs`, `erros_e_solucoes`).
- **Hybrid search**: Combines FTS5 keyword matching with local ONNX embeddings (`BAAI/bge-small-en-v1.5` via `fastembed`, 384 dimensions).
- **Conversation & artifact search (`v1.1`)**: Search past user prompts (`history.jsonl`) and agent Markdown artifacts (`brain/*.md`).
- **Context optimization (`v1.1.2`)**: Salience-based token-budgeted compaction for large conversation contexts.
- **Automated lifecycle hooks (`v1.1.2`)**: Origin-to-end session tracing (`traces/<session_id>.jsonl`) and automatic handoff compaction on `session_end`.
- **Agent observability (`v1.1.3`)**: Structured JSONL logging and querying of all agent/subagent commands, functions, and tool calls (`observability/actions.jsonl` and `observability/<agente>.jsonl`).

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

### Automated Hooks CLI

Install lifecycle hooks into Claude Code (`~/.claude/settings.json`):

```bash
uv run cross-memory-hook --event session_start --install-claude
```

Or record a trace event directly:

```bash
uv run cross-memory-hook --event session_end --agente claude-code --session-id sess-001
```

### MCP Tools

- `memory_save(agente, cluster_label, vector_text, payload_kv=None, workspace="")` — Save a memory to Markdown and SQLite + vector index.
- `memory_search(query, cluster_label=None, limit=5)` — Hybrid FTS5 + vector search across labeled clusters.
- `memory_list_clusters()` — List all labeled clusters and their item counts.
- `memory_search_conversations(query, limit=10)` — Search past user prompts (`history.jsonl`) and agent Markdown artifacts (`brain/`).
- `memory_context_optimization(text, query="", max_tokens=800)` — Compact a large conversation context into a token-budgeted salience digest.
- `memory_log_action(agente, action_type, name, args=None, result_summary="", status="ok", session_id="", workspace="")` — Log an agent/subagent command, function, or tool call.
- `memory_get_actions(agente=None, action_type=None, limit=20)` — Query recent logged agent/subagent actions.

## Testing

```bash
uv run python tests/test_core.py
```
