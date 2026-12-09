"""MCP stdio server for cross-memory."""

import argparse
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from cross_memory.service import CrossMemoryService
from cross_memory.tool_cache import ToolCache

mcp = MCPServer("cross-memory")
_service: CrossMemoryService | None = None
_tool_cache: ToolCache | None = None


def _get_service() -> CrossMemoryService:
    global _service
    if _service is None:
        _service = CrossMemoryService()
    return _service


def _get_tool_cache() -> ToolCache:
    global _tool_cache
    service = _get_service()
    if _tool_cache is None or _tool_cache.conn is not service.conn:
        _tool_cache = ToolCache(conn=service.conn, data_dir=service.data_dir)
    return _tool_cache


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
    workspace: str | None = None,
    include_cache: bool = True,
) -> list[dict[str, Any]]:
    """Fast unified search across distilled memories (FTS5 + vector) and warm tool cache (FTS5)."""
    return _get_service().search(
        query=query,
        cluster_label=cluster_label,
        limit=limit,
        workspace=workspace,
        include_cache=include_cache,
    )


@mcp.tool()
def memory_list_clusters() -> list[dict[str, Any]]:
    """List all labeled memory clusters and their item counts."""
    return _get_service().clusters()


@mcp.tool()
def memory_search_conversations(
    query: str,
    limit: int = 10,
    workspace: str | None = None,
    agente: str | None = None,
) -> list[dict[str, Any]]:
    """Search raw conversation history (history.jsonl, brain/*.md, traces/*.jsonl) with optional workspace/agente filters."""
    return _get_service().search_conversations(
        query=query,
        limit=limit,
        workspace=workspace,
        agente=agente,
    )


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


@mcp.tool()
def tool_cache_get(
    tool_name: str = "",
    server_name: str = "",
    args: dict[str, Any] | None = None,
    workspace: str = "",
    cache_key: str | None = None,
    fingerprint: str | None = None,
    source_path: str | None = None,
    include_blob: bool = False,
) -> dict[str, Any]:
    """Lookup a cached tool output or giant-file summary by key or canonical call args."""
    return _get_tool_cache().get(
        tool_name=tool_name,
        server_name=server_name,
        args=args,
        workspace=workspace,
        cache_key=cache_key,
        fingerprint=fingerprint,
        source_path=source_path,
        include_blob=include_blob,
    )


@mcp.tool()
def tool_cache_put(
    tool_name: str,
    content: str,
    server_name: str = "",
    args: dict[str, Any] | None = None,
    workspace: str = "",
    ttl_policy: str = "session",
    classification: str | None = None,
    pinned: bool = False,
    tier: str | None = None,
    source_path: str = "",
    fingerprint: str = "",
    summary_query: str = "",
) -> dict[str, Any]:
    """Store an informational tool output (mcp_output) or large content blob (giant_file)."""
    return _get_tool_cache().put(
        tool_name=tool_name,
        content=content,
        server_name=server_name,
        args=args,
        workspace=workspace,
        ttl_policy=ttl_policy,
        classification=classification,
        pinned=pinned,
        tier=tier,
        source_path=source_path,
        fingerprint=fingerprint,
        summary_query=summary_query,
    )


@mcp.tool()
def tool_cache_stats() -> dict[str, Any]:
    """Return 2-tier tool cache stats, hit rate, tier sizes, and eviction counters."""
    return _get_tool_cache().stats()


def main() -> None:
    parser = argparse.ArgumentParser(description="cross-memory MCP server")
    parser.add_argument("--data-dir", type=Path, default=None, help="Centralized data directory")
    args, _ = parser.parse_known_args()

    global _service, _tool_cache
    _service = CrossMemoryService(data_dir=args.data_dir)
    _tool_cache = ToolCache(conn=_service.conn, data_dir=_service.data_dir)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
