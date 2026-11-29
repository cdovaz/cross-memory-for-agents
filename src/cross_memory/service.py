"""Core service: simultaneous SQLite + Markdown capture and fast vector retrieval."""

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
    ) -> list[dict[str, Any]]:
        """Search across labeled vector clusters using hybrid FTS5 + sqlite-vec."""
        query_embedding = embed_text(query)
        return hybrid_search(
            self.conn,
            query=query,
            query_embedding=query_embedding,
            cluster_label=cluster_label,
            limit=limit,
        )

    def clusters(self) -> list[dict[str, Any]]:
        """List all labeled clusters and their item counts."""
        return list_clusters(self.conn)

    def search_conversations(
        self,
        *,
        query: str,
        limit: int = 10,
        history_path: Path | None = None,
        brain_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Search past user prompts and agent artifacts across conversations."""
        return search_conversations(
            query=query,
            limit=limit,
            history_path=history_path,
            brain_dir=brain_dir,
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
