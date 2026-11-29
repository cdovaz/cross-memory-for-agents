"""MCP stdio server for cross-memory."""

import argparse
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from cross_memory.service import CrossMemoryService

mcp = MCPServer("cross-memory")
_service: CrossMemoryService | None = None


def _get_service() -> CrossMemoryService:
    global _service
    if _service is None:
        _service = CrossMemoryService()
    return _service


@mcp.tool()
def memory_save(
    agente: str,
    cluster_label: str,
    vector_text: str,
    payload_kv: dict[str, Any] | None = None,
    workspace: str = "",
) -> dict[str, Any]:
    """Save a memory simultaneously to Markdown (with `agente` header) and SQLite + vector cluster.

    Args:
        agente: Agent/platform that generated this memory (e.g. 'antigravity-cli', 'claude-code', 'codex').
        cluster_label: Cluster label (e.g. 'links de internet', 'decisoes', 'comandos').
        vector_text: Text to be vectorized (e.g. 'GitHub - repositório principal do projeto').
        payload_kv: Non-vectorized key-value data attached to the vector (e.g. {'url': 'https://...'}).
        workspace: Optional workspace path.
    """
    return _get_service().capture(
        agente=agente,
        cluster_label=cluster_label,
        vector_text=vector_text,
        payload_kv=payload_kv,
        workspace=workspace,
    )


@mcp.tool()
def memory_search(
    query: str,
    cluster_label: str | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Fast hybrid search (FTS5 + vector) across labeled clusters."""
    return _get_service().search(query=query, cluster_label=cluster_label, limit=limit)


@mcp.tool()
def memory_list_clusters() -> list[dict[str, Any]]:
    """List all labeled memory clusters and their item counts."""
    return _get_service().clusters()


@mcp.tool()
def memory_search_conversations(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Search past user prompts (history.jsonl) and agent markdown artifacts (brain/)."""
    return _get_service().search_conversations(query=query, limit=limit)


@mcp.tool()
def memory_context_optimization(text: str, query: str = "", max_tokens: int = 800) -> dict[str, Any]:
    """Compact a large conversation context into a token-budgeted salience digest."""
    return _get_service().optimize_context(text=text, query=query, max_tokens=max_tokens)


@mcp.tool()
def memory_log_action(
    agente: str,
    action_type: str,
    name: str,
    args: dict[str, Any] | None = None,
    result_summary: str = "",
    status: str = "ok",
    session_id: str = "",
    workspace: str = "",
) -> dict[str, Any]:
    """Log an agent or subagent command, function, or tool call for observability."""
    return _get_service().log_action(
        agente=agente,
        action_type=action_type,
        name=name,
        args=args,
        result_summary=result_summary,
        status=status,
        session_id=session_id,
        workspace=workspace,
    )


@mcp.tool()
def memory_get_actions(
    agente: str | None = None,
    action_type: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Query recent logged commands, functions, and tool calls from agents/subagents."""
    return _get_service().get_actions(agente=agente, action_type=action_type, limit=limit)


def main() -> None:
    parser = argparse.ArgumentParser(description="cross-memory MCP server")
    parser.add_argument("--data-dir", type=Path, default=None, help="Centralized data directory")
    args, _ = parser.parse_known_args()

    global _service
    _service = CrossMemoryService(data_dir=args.data_dir)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
