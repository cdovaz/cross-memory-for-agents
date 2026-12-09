"""Isolated unit tests for Frente B: unified memory_search and split memory_search_conversations."""

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cross_memory import mcp_server
from cross_memory.service import CrossMemoryService
from cross_memory.tool_cache import ToolCache


def test_unified_memory_search_and_include_cache_flag() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        svc = CrossMemoryService(data_dir=Path(tmp))
        tc = ToolCache(conn=svc.conn, data_dir=svc.data_dir)

        mem = svc.capture(
            agente="antigravity-cli",
            cluster_label="decisoes",
            vector_text="Kubernetes ingress timeout configuration for api gateway",
            payload_kv={"timeout": "30s"},
            workspace="C:\\proj\\alpha",
        )
        tc.put(
            tool_name="kubectl_describe",
            server_name="k8s",
            content="Kubernetes ingress timeout annotation nginx.ingress.kubernetes.io " * 5,
            workspace="C:/proj/alpha/",
            ttl_policy="session",
        )

        # Unified search (default include_cache=True)
        unified = svc.search(query="Kubernetes ingress timeout", limit=5)
        sources = {item["source"] for item in unified}
        assert sources == {"memory", "tool_cache"}, f"Expected both sources, got {sources}"

        scores = [item["score"] for item in unified]
        assert scores == sorted(scores, reverse=True), f"Scores not descending: {scores}"

        mem_item = next(item for item in unified if item["source"] == "memory")
        assert mem_item["id"] == mem["id"]
        assert mem_item["cluster_label"] == "decisoes"
        assert "vector_text" in mem_item and "payload_kv" in mem_item

        cache_item = next(item for item in unified if item["source"] == "tool_cache")
        assert cache_item["tool_name"] == "kubectl_describe"
        assert cache_item["server_name"] == "k8s"
        assert "id" in cache_item and "vector_text" in cache_item and "payload_kv" in cache_item

        # include_cache=False returns only distilled memories
        mem_only = svc.search(
            query="Kubernetes ingress timeout",
            limit=5,
            include_cache=False,
        )
        assert len(mem_only) == 1
        assert all(item["source"] == "memory" for item in mem_only)

        svc.close()


def test_memory_search_workspace_cluster_and_expiration() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        svc = CrossMemoryService(data_dir=Path(tmp))
        tc = ToolCache(conn=svc.conn, data_dir=svc.data_dir)

        svc.capture(
            agente="claude-code",
            cluster_label="decisoes",
            vector_text="Postgres connection pool tuning for alpha",
            workspace="C:\\proj\\alpha\\",
        )
        svc.capture(
            agente="claude-code",
            cluster_label="decisoes",
            vector_text="Postgres connection pool tuning for beta",
            workspace="C:\\proj\\beta\\",
        )

        tc.put(
            tool_name="psql_query",
            server_name="pg",
            content="Postgres pool max_connections 100 in alpha " * 5,
            workspace="C:/proj/alpha",
            ttl_policy="session",
        )
        expired_put = tc.put(
            tool_name="psql_expired",
            server_name="pg",
            content="Postgres expired pool output in alpha " * 5,
            workspace="C:/proj/alpha",
            ttl_policy="ephemeral",
        )
        pinned_put = tc.put(
            tool_name="psql_pinned",
            server_name="pg",
            content="Postgres pinned pool output in alpha " * 5,
            workspace="C:/proj/alpha",
            ttl_policy="ephemeral",
            pinned=True,
        )
        tc.put(
            tool_name="psql_beta",
            server_name="pg",
            content="Postgres pool output in beta " * 5,
            workspace="C:/proj/beta",
            ttl_policy="session",
        )

        # Force expire both ephemeral rows; pinned must survive, unpinned must be filtered out.
        past = time.time() - 60
        svc.conn.execute(
            "UPDATE tool_cache SET expires_at = ? WHERE cache_key IN (?, ?)",
            (past, expired_put["cache_key"], pinned_put["cache_key"]),
        )
        svc.conn.commit()

        alpha_results = svc.search(
            query="Postgres pool",
            workspace="c:/proj/alpha",
            limit=10,
        )
        assert any(r["source"] == "memory" and "alpha" in r["vector_text"] for r in alpha_results)
        assert all("beta" not in r.get("workspace", "").lower() for r in alpha_results)

        cache_tools = {r["tool_name"] for r in alpha_results if r["source"] == "tool_cache"}
        assert "psql_query" in cache_tools
        assert "psql_pinned" in cache_tools
        assert "psql_expired" not in cache_tools
        assert "psql_beta" not in cache_tools

        # Specific memory cluster_label excludes unrelated tool_cache
        cluster_only = svc.search(
            query="Postgres pool",
            cluster_label="decisoes",
            workspace="C:/proj/alpha",
            limit=10,
        )
        assert cluster_only
        assert all(r["source"] == "memory" for r in cluster_only)

        svc.close()


def test_memory_search_graceful_missing_tool_cache_fts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        svc = CrossMemoryService(data_dir=Path(tmp))
        svc.capture(
            agente="codex",
            cluster_label="comandos",
            vector_text="pytest isolated temporary directory command",
            workspace="ws-graceful",
        )
        svc.conn.execute("DROP TABLE tool_cache_fts")
        svc.conn.commit()

        results = svc.search(query="pytest isolated", include_cache=True)
        assert len(results) == 1
        assert results[0]["source"] == "memory"
        svc.close()


def test_search_conversations_all_sources_and_filters() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_dir = root / "data"
        data_dir.mkdir(parents=True)
        hist_path = root / "history.jsonl"
        brain_dir = root / "brain"
        traces_dir = data_dir / "traces"
        traces_dir.mkdir(parents=True)

        # history.jsonl
        history_entries = [
            {
                "display": "Implementar deploy pipeline no projeto alpha",
                "conversationId": "conv-alpha-1",
                "workspace": "C:\\proj\\alpha\\",
                "timestamp": 1790000001000,
            },
            {
                "display": "Ajustar deploy pipeline no projeto beta",
                "conversationId": "conv-beta-1",
                "workspace": "C:\\proj\\beta\\",
                "timestamp": 1790000002000,
            },
        ]
        hist_path.write_text(
            "\n".join(json.dumps(e) for e in history_entries) + "\n",
            encoding="utf-8",
        )

        # brain/*.md (inherits workspace via conversationId from history.jsonl)
        (brain_dir / "conv-alpha-1").mkdir(parents=True)
        (brain_dir / "conv-alpha-1" / "plan.md").write_text(
            "# Deploy Pipeline Plan\nSteps to validate staging rollout for alpha.",
            encoding="utf-8",
        )
        (brain_dir / "conv-beta-1").mkdir(parents=True)
        (brain_dir / "conv-beta-1" / "plan.md").write_text(
            "# Deploy Pipeline Plan\nSteps for beta rollout.",
            encoding="utf-8",
        )

        # traces/*.jsonl
        trace_lines = [
            {
                "ts": "2026-12-08T22:00:00-03:00",
                "event": "PostToolUse",
                "agente": "claude-code",
                "session_id": "sess-claude-1",
                "workspace": "C:\\proj\\alpha",
                "branch": "feat/deploy",
                "payload": {"tool_name": "Bash", "summary": "deploy pipeline dry run ok"},
            },
            {
                "ts": "2026-12-08T22:05:00-03:00",
                "event": "PostToolUse",
                "agente": "codex",
                "session_id": "sess-codex-1",
                "workspace": "C:\\proj\\beta",
                "branch": "main",
                "payload": {"tool_name": "Shell", "summary": "deploy pipeline beta ok"},
            },
        ]
        (traces_dir / "sess-claude-1.jsonl").write_text(
            json.dumps(trace_lines[0]) + "\n", encoding="utf-8"
        )
        (traces_dir / "sess-codex-1.jsonl").write_text(
            json.dumps(trace_lines[1]) + "\n", encoding="utf-8"
        )

        svc = CrossMemoryService(data_dir=data_dir)

        # Unfiltered search returns all 3 source types
        all_hits = svc.search_conversations(
            query="deploy pipeline",
            limit=20,
            history_path=hist_path,
            brain_dir=brain_dir,
        )
        assert {h["source"] for h in all_hits} == {
            "user_prompt",
            "agent_artifact",
            "agent_trace",
        }

        # Filter by workspace=C:/proj/alpha
        alpha_hits = svc.search_conversations(
            query="deploy pipeline",
            workspace="C:/proj/alpha",
            limit=20,
            history_path=hist_path,
            brain_dir=brain_dir,
        )
        assert len(alpha_hits) == 3
        assert {h["source"] for h in alpha_hits} == {
            "user_prompt",
            "agent_artifact",
            "agent_trace",
        }
        assert all("beta" not in h["snippet"].lower() for h in alpha_hits)

        # Filter by agente=claude-code
        claude_hits = svc.search_conversations(
            query="deploy pipeline",
            agente="claude-code",
            limit=20,
            history_path=hist_path,
            brain_dir=brain_dir,
        )
        assert len(claude_hits) == 1
        assert claude_hits[0]["source"] == "agent_trace"
        assert claude_hits[0]["agente"] == "claude-code"

        # Empty query with workspace filter resumes recent items in workspace
        resume_alpha = svc.search_conversations(
            query="",
            workspace="c:\\proj\\alpha\\",
            limit=10,
            history_path=hist_path,
            brain_dir=brain_dir,
        )
        assert len(resume_alpha) == 3

        # Empty query without filters returns []
        assert (
            svc.search_conversations(
                query="",
                history_path=hist_path,
                brain_dir=brain_dir,
            )
            == []
        )

        svc.close()


def test_mcp_server_wrappers_compatibility() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        svc = CrossMemoryService(data_dir=root)
        tc = ToolCache(conn=svc.conn, data_dir=svc.data_dir)
        svc.capture(
            agente="antigravity-cli",
            cluster_label="links",
            vector_text="FastAPI routing reference docs",
            workspace="ws-mcp",
        )
        tc.put(
            tool_name="fetch_url",
            server_name="web",
            content="FastAPI routing APIRouter dependency injection " * 5,
            workspace="ws-mcp",
        )
        traces_dir = root / "traces"
        traces_dir.mkdir(parents=True)
        (traces_dir / "s1.jsonl").write_text(
            json.dumps(
                {
                    "ts": "2026-12-08T22:10:00-03:00",
                    "event": "UserPromptSubmit",
                    "agente": "claude-code",
                    "session_id": "s1",
                    "workspace": "ws-mcp",
                    "payload": {"prompt": "debug FastAPI routing"},
                }
            )
            + "\n",
            encoding="utf-8",
        )

        old_service, old_tc = mcp_server._service, mcp_server._tool_cache
        try:
            mcp_server._service = svc
            mcp_server._tool_cache = tc

            res_default = mcp_server.memory_search(query="FastAPI routing")
            assert {r["source"] for r in res_default} == {"memory", "tool_cache"}

            res_no_cache = mcp_server.memory_search(
                query="FastAPI routing",
                workspace="ws-mcp",
                include_cache=False,
            )
            assert len(res_no_cache) == 1
            assert res_no_cache[0]["source"] == "memory"

            conv_hits = mcp_server.memory_search_conversations(
                query="FastAPI routing",
                workspace="ws-mcp",
                agente="claude-code",
            )
            assert len(conv_hits) == 1
            assert conv_hits[0]["source"] == "agent_trace"
        finally:
            mcp_server._service = old_service
            mcp_server._tool_cache = old_tc
            svc.close()


def main() -> None:
    test_unified_memory_search_and_include_cache_flag()
    test_memory_search_workspace_cluster_and_expiration()
    test_memory_search_graceful_missing_tool_cache_fts()
    test_search_conversations_all_sources_and_filters()
    test_mcp_server_wrappers_compatibility()
    print("ALL SEARCH SPLIT TESTS PASSED")


if __name__ == "__main__":
    main()
