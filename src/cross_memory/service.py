"""Core service: simultaneous SQLite + Markdown capture and fast vector retrieval."""

import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cross_memory.config import get_data_dir, get_db_path, get_memories_dir
from cross_memory.context_optimizer import optimize_context
from cross_memory.conversation_search import search_conversations
from cross_memory.db import connect_db, hybrid_search, init_schema, insert_memory, list_clusters
from cross_memory.embedder import embed_text
from cross_memory.markdown_store import write_memory_markdown
from cross_memory.observability import log_agent_action, query_agent_actions

_TOOL_CACHE_CLUSTER_ALIASES = frozenset({"tool_cache", "mcp_output", "giant_file"})


def _normalize_workspace(workspace: str) -> str:
    return workspace.strip().replace("\\", "/").rstrip("/").lower()


def _search_tool_cache(
    conn: sqlite3.Connection,
    *,
    query: str,
    workspace: str | None = None,
    tier: str | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Search warm non-expired tool cache entries via tool_cache_fts."""
    if limit <= 0 or not query.strip():
        return []

    tokens = re.findall(r"[0-9A-Za-zÀ-ÿ_]+", query)
    if not tokens:
        return []
    fts_query = " OR ".join(f'"{tok}"' for tok in tokens)

    try:
        has_fts = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tool_cache_fts'"
        ).fetchone()
        if not has_fts:
            return []
        cols = {row[1] for row in conn.execute("PRAGMA table_info(tool_cache)").fetchall()}
        if not cols:
            return []

        conditions = ["tool_cache_fts MATCH ?"]
        params: list[Any] = [fts_query]

        if "expires_at" in cols:
            if "pinned" in cols:
                conditions.append("(tc.expires_at IS NULL OR tc.expires_at > ? OR tc.pinned = 1)")
            else:
                conditions.append("(tc.expires_at IS NULL OR tc.expires_at > ?)")
            params.append(time.time())

        if workspace is not None and workspace.strip() and "workspace" in cols:
            conditions.append(
                "REPLACE(RTRIM(RTRIM(LOWER(TRIM(tc.workspace)), '/'), char(92)), char(92), '/') = ?"
            )
            params.append(_normalize_workspace(workspace))

        if tier is not None and ("tier" in cols or "category" in cols):
            tier_col = "tier" if "tier" in cols else "category"
            conditions.append(f"tc.{tier_col} = ?")
            params.append(tier)

        sql = (
            "SELECT tc.*, bm25(tool_cache_fts) AS fts_rank "
            "FROM tool_cache_fts "
            "JOIN tool_cache tc ON tc.rowid = tool_cache_fts.rowid "
            f"WHERE {' AND '.join(conditions)} "
            "ORDER BY fts_rank ASC "
            "LIMIT ?"
        )
        rows = conn.execute(sql, (*params, limit)).fetchall()
    except sqlite3.Error:
        return []

    results: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        d = dict(row)
        entry_tier = str(d.get("tier") or d.get("category") or "mcp_output")
        summary = str(d.get("summary_text") or d.get("payload_text") or "")[:500]
        value_score = float(d.get("value_score") or 0.0)
        hit_count = int(d.get("hit_count") or 0)
        pinned = bool(d.get("pinned") or 0)
        rrf_base = 1.0 / (60 + idx)
        bonus = (
            min(0.005, max(0.0, value_score) * 0.004)
            + (0.002 if pinned else 0.0)
            + min(0.002, hit_count * 0.0002)
        )
        score = round(rrf_base + bonus, 6)

        cache_key = str(d.get("cache_key") or d.get("rowid") or "")
        tool_name = str(d.get("tool_name") or "")
        server_name = str(d.get("server_name") or "")
        expires_at = d.get("expires_at")

        results.append(
            {
                "source": "tool_cache",
                "id": cache_key,
                "cache_key": cache_key,
                "cluster_label": "tool_cache",
                "tier": entry_tier,
                "tool_name": tool_name,
                "server_name": server_name,
                "workspace": str(d.get("workspace") or ""),
                "vector_text": summary,
                "summary_text": summary,
                "payload_kv": {
                    "tool_name": tool_name,
                    "server_name": server_name,
                    "tier": entry_tier,
                    "cache_key": cache_key,
                    "hit_count": hit_count,
                    "pinned": pinned,
                    "expires_at": expires_at,
                },
                "hit_count": hit_count,
                "pinned": pinned,
                "expires_at": expires_at,
                "value_score": value_score,
                "score": score,
            }
        )
    return results


class CrossMemoryService:
    """Manages dual-write (SQLite + Markdown) and labeled cluster vector search."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or get_data_dir()
        self.memories_dir = get_memories_dir(self.data_dir)
        self.db_path = get_db_path(self.data_dir)
        self.conn = connect_db(self.db_path)
        init_schema(self.conn)

    def capture(
        self,
        *,
        agente: str,
        cluster_label: str,
        vector_text: str,
        payload_kv: dict[str, Any] | None = None,
        workspace: str = "",
    ) -> dict[str, Any]:
        """Simultaneously write Markdown (with `agente` header) and SQLite + vector."""
        memory_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        kv = payload_kv or {}

        md_path = write_memory_markdown(
            self.memories_dir,
            memory_id=memory_id,
            agente=agente,
            cluster_label=cluster_label,
            vector_text=vector_text,
            payload_kv=kv,
            workspace=workspace,
            created_at=created_at,
        )

        embedding = embed_text(vector_text)
        insert_memory(
            self.conn,
            memory_id=memory_id,
            cluster_label=cluster_label,
            agent=agente,
            vector_text=vector_text,
            payload_kv=kv,
            md_path=str(md_path),
            workspace=workspace,
            created_at=created_at,
            embedding=embedding,
        )

        return {
            "id": memory_id,
            "agente": agente,
            "cluster_label": cluster_label,
            "vector_text": vector_text,
            "payload_kv": kv,
            "md_path": str(md_path),
            "created_at": created_at,
        }

    def search(
        self,
        *,
        query: str,
        cluster_label: str | None = None,
        limit: int = 5,
        workspace: str | None = None,
        include_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Search across distilled memories (FTS5 + vector) and warm tool cache (FTS5)."""
        if limit <= 0:
            return []

        norm_ws = _normalize_workspace(workspace) if workspace and workspace.strip() else None
        mem_fetch_limit = max(limit * 10, 50) if norm_ws is not None else limit

        query_embedding = embed_text(query)
        raw_memories = hybrid_search(
            self.conn,
            query=query,
            query_embedding=query_embedding,
            cluster_label=cluster_label,
            limit=mem_fetch_limit,
        )

        memory_items: list[dict[str, Any]] = []
        for row in raw_memories:
            if norm_ws is not None:
                row_ws = _normalize_workspace(str(row.get("workspace") or ""))
                if row_ws != norm_ws:
                    continue
            item = dict(row)
            item["source"] = "memory"
            memory_items.append(item)
            if len(memory_items) >= limit:
                break

        should_search_cache = include_cache and (
            cluster_label is None or cluster_label in _TOOL_CACHE_CLUSTER_ALIASES
        )
        if not should_search_cache:
            return memory_items[:limit]

        cache_tier = cluster_label if cluster_label in ("mcp_output", "giant_file") else None
        cache_items = _search_tool_cache(
            self.conn,
            query=query,
            workspace=workspace,
            tier=cache_tier,
            limit=limit,
        )
        if not cache_items:
            return memory_items[:limit]

        merged = memory_items + cache_items
        merged.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
        return merged[:limit]

    def clusters(self) -> list[dict[str, Any]]:
        """List all labeled clusters and their item counts."""
        return list_clusters(self.conn)

    def search_conversations(
        self,
        *,
        query: str,
        limit: int = 10,
        workspace: str | None = None,
        agente: str | None = None,
        history_path: Path | None = None,
        brain_dir: Path | None = None,
        traces_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Search raw conversation history (history.jsonl, brain/*.md, and traces/*.jsonl)."""
        return search_conversations(
            query=query,
            limit=limit,
            workspace=workspace,
            agente=agente,
            history_path=history_path,
            brain_dir=brain_dir,
            traces_dir=traces_dir if traces_dir is not None else (self.data_dir / "traces"),
        )

    def optimize_context(
        self,
        *,
        text: str,
        query: str = "",
        max_tokens: int = 800,
    ) -> dict[str, Any]:
        """Compact a large conversation context into a token-budgeted salience digest."""
        return optimize_context(text=text, query=query, max_tokens=max_tokens)

    def log_action(
        self,
        *,
        agente: str,
        action_type: str,
        name: str,
        args: dict[str, Any] | None = None,
        result_summary: str = "",
        status: str = "ok",
        session_id: str = "",
        workspace: str = "",
    ) -> dict[str, Any]:
        """Log an agent/subagent command, function, or tool call."""
        return log_agent_action(
            agente=agente,
            action_type=action_type,
            name=name,
            args=args,
            result_summary=result_summary,
            status=status,
            session_id=session_id,
            workspace=workspace,
            data_dir=self.data_dir,
        )

    def get_actions(
        self,
        *,
        agente: str | None = None,
        action_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Query recent logged agent/subagent actions."""
        return query_agent_actions(
            agente=agente,
            action_type=action_type,
            limit=limit,
            data_dir=self.data_dir,
        )

    def close(self) -> None:
        self.conn.close()
