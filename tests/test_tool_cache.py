"""Isolated unit tests for 2-tier Tool Cache (Trilha 2)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cross_memory import mcp_server  # noqa: E402
from cross_memory.db import connect_db, init_schema, insert_memory, list_clusters  # noqa: E402
from cross_memory.embedder import EMBEDDING_DIM  # noqa: E402
from cross_memory.service import CrossMemoryService  # noqa: E402
from cross_memory.tool_cache import (  # noqa: E402
    CLASSIFICATION_COMMAND,
    CLASSIFICATION_INFORMATIONAL,
    TIER_GIANT_FILE,
    TIER_MCP_OUTPUT,
    ToolCache,
    build_cache_key,
    classify_tool_call,
    compute_file_fingerprint,
    compute_value_score,
)


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class TestToolCache(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "test_memory.db"
        self.conn = connect_db(self.db_path)
        init_schema(self.conn)
        self.clock = FakeClock()
        self.cache = ToolCache(
            conn=self.conn,
            data_dir=self.tmp_dir,
            giant_threshold_bytes=8192,
            max_entries=5,
            summary_max_tokens=120,
            clock=self.clock,
        )

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def test_schema_preserves_existing_memories_and_is_idempotent(self) -> None:
        init_schema(self.conn)
        insert_memory(
            self.conn,
            memory_id="mem-1",
            cluster_label="decisoes",
            agent="test-agent",
            vector_text="Use WAL mode",
            payload_kv={"ok": True},
            md_path="memories/decisoes/mem-1.md",
            workspace=str(self.tmp_dir),
            created_at="2026-01-01T00:00:00Z",
            embedding=[0.0] * EMBEDDING_DIM,
        )
        clusters = list_clusters(self.conn)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]["label"], "decisoes")

    def test_order_invariant_key_canonicalization(self) -> None:
        k1 = build_cache_key(
            "read_file",
            server_name="fs",
            args={"b": 2, "a": {"y": 10, "x": 5}},
            workspace="/repo",
        )
        k2 = build_cache_key(
            "read_file",
            server_name="fs",
            args={"a": {"x": 5, "y": 10}, "b": 2},
            workspace="/repo",
        )
        k3 = build_cache_key(
            "read_file",
            server_name="fs",
            args={"a": {"x": 5, "y": 10}, "b": 3},
            workspace="/repo",
        )
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)

    def test_classification_command_never_persists(self) -> None:
        self.assertEqual(classify_tool_call("run_command"), CLASSIFICATION_COMMAND)
        self.assertEqual(classify_tool_call("write_file"), CLASSIFICATION_COMMAND)
        self.assertEqual(classify_tool_call("git_push"), CLASSIFICATION_COMMAND)
        self.assertEqual(classify_tool_call("read_file"), CLASSIFICATION_INFORMATIONAL)
        self.assertEqual(classify_tool_call("get_command_history"), CLASSIFICATION_INFORMATIONAL)

        res = self.cache.put(
            tool_name="run_command",
            server_name="shell",
            args={"cmd": "pytest"},
            content="All tests passed",
        )
        self.assertFalse(res["stored"])
        self.assertEqual(res["classification"], CLASSIFICATION_COMMAND)
        self.assertEqual(res["ttl_seconds"], 0)

        forced = self.cache.put(
            tool_name="read_file",
            args={"path": "a.txt"},
            content="abc",
            classification="COMMAND",
        )
        self.assertFalse(forced["stored"])
        self.assertEqual(self.cache.stats()["total_entries"], 0)

    def test_mcp_output_tier_ttl_and_fts5_search(self) -> None:
        ephem = self.cache.put(
            tool_name="search_docs",
            server_name="docs",
            args={"q": "sqlite fts5"},
            content="SQLite FTS5 supports fast full-text indexing with unicode61 tokenizer.",
            ttl_policy="ephemeral",
        )
        sess = self.cache.put(
            tool_name="get_schema",
            server_name="db",
            args={"table": "tool_cache"},
            content="CREATE TABLE tool_cache stores cached summaries and payloads.",
            ttl_policy="session",
        )
        pinned = self.cache.put(
            tool_name="read_architecture",
            server_name="repo",
            args={"doc": "arch"},
            content="Architecture uses two-tier caching and value-based eviction.",
            ttl_policy="pinned",
        )
        self.assertEqual(ephem["tier"], TIER_MCP_OUTPUT)
        self.assertEqual(sess["tier"], TIER_MCP_OUTPUT)
        self.assertTrue(pinned["pinned"])
        self.assertIsNone(pinned["expires_at"])

        hits = self.cache.search("unicode61")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["tool_name"], "search_docs")

        self.clock.advance(301)
        miss = self.cache.get(tool_name="search_docs", server_name="docs", args={"q": "sqlite fts5"})
        self.assertFalse(miss["hit"])
        self.assertTrue(miss.get("invalidated"))
        self.assertEqual(miss["reason"], "expired")

        sess_hit = self.cache.get(tool_name="get_schema", server_name="db", args={"table": "tool_cache"})
        self.assertTrue(sess_hit["hit"])
        self.assertEqual(sess_hit["hit_count"], 1)

        self.clock.advance(15000)
        sess_miss = self.cache.get(tool_name="get_schema", server_name="db", args={"table": "tool_cache"})
        self.assertFalse(sess_miss["hit"])

        pinned_hit = self.cache.get(tool_name="read_architecture", server_name="repo", args={"doc": "arch"})
        self.assertTrue(pinned_hit["hit"])

        self.conn.execute("INSERT INTO tool_cache_fts(tool_cache_fts) VALUES('integrity-check')")

    def test_giant_file_tier_blob_and_fingerprint_invalidation(self) -> None:
        source_file = self.tmp_dir / "large_log.txt"
        lines = [f"INFO line {i}: processing module_{i % 7} latency={i * 2}ms" for i in range(400)]
        original_content = "\n".join(lines)
        self.assertGreater(len(original_content.encode("utf-8")), 8192)
        source_file.write_text(original_content, encoding="utf-8")

        put_res = self.cache.put(
            tool_name="read_file",
            server_name="fs",
            args={"path": str(source_file)},
            content=original_content,
            source_path=str(source_file),
            summary_query="latency module",
        )
        self.assertTrue(put_res["stored"])
        self.assertEqual(put_res["tier"], TIER_GIANT_FILE)
        blob_path = Path(put_res["blob_path"])
        self.assertTrue(blob_path.is_file())
        self.assertEqual(blob_path.parent, self.tmp_dir / "cache" / "blobs")
        self.assertEqual(blob_path.read_text(encoding="utf-8"), original_content)

        row = self.conn.execute(
            "SELECT payload_text, summary_text FROM tool_cache WHERE cache_key = ?",
            (put_res["cache_key"],),
        ).fetchone()
        self.assertEqual(row["payload_text"], "")
        self.assertTrue(len(row["summary_text"]) > 0)
        self.assertLess(len(row["summary_text"]), len(original_content))

        summary_hit = self.cache.get(
            tool_name="read_file",
            server_name="fs",
            args={"path": str(source_file)},
            include_blob=False,
        )
        self.assertTrue(summary_hit["hit"])
        self.assertEqual(summary_hit["payload_text"], "")
        self.assertEqual(summary_hit["summary_text"], row["summary_text"])

        full_hit = self.cache.get(
            tool_name="read_file",
            server_name="fs",
            args={"path": str(source_file)},
            include_blob=True,
        )
        self.assertTrue(full_hit["hit"])
        self.assertEqual(full_hit["payload_text"], original_content)

        # Modify backing file -> fingerprint changes -> cache entry & blob invalidated
        source_file.write_text(original_content + "\nUPDATED", encoding="utf-8")
        new_fp = compute_file_fingerprint(source_file)
        self.assertNotEqual(new_fp, put_res["fingerprint"])

        invalidated = self.cache.get(
            tool_name="read_file",
            server_name="fs",
            args={"path": str(source_file)},
        )
        self.assertFalse(invalidated["hit"])
        self.assertTrue(invalidated.get("invalidated"))
        self.assertEqual(invalidated["reason"], "fingerprint_mismatch")
        self.assertFalse(blob_path.exists())

    def test_value_score_norm_size_penalty_and_eviction_protects_pinned(self) -> None:
        now = self.clock()
        small_score = compute_value_score(byte_size=256, hit_count=2, last_accessed_at=now, now=now)
        large_score = compute_value_score(byte_size=50_000, hit_count=2, last_accessed_at=now, now=now)
        stale_score = compute_value_score(
            byte_size=256, hit_count=2, last_accessed_at=now - 7200, now=now
        )
        self.assertGreater(small_score, large_score)
        self.assertGreater(small_score, stale_score)

        # Fill max_entries=5: 1 pinned, 1 giant stale low-value, 3 hot small entries
        self.cache.put(
            tool_name="read_pinned",
            args={"id": 0},
            content="pinned config",
            pinned=True,
        )
        giant_victim = self.cache.put(
            tool_name="read_giant_victim",
            args={"id": 1},
            content="X" * 12000,
        )
        self.clock.advance(3600)

        for idx in range(2, 5):
            self.cache.put(tool_name="read_hot", args={"id": idx}, content=f"hot-{idx}")
            self.cache.get(tool_name="read_hot", args={"id": idx})

        # Adding 6th entry triggers prune() -> giant_victim should be evicted, pinned kept
        self.cache.put(tool_name="read_new", args={"id": 5}, content="fresh entry")

        stats = self.cache.stats()
        self.assertEqual(stats["total_entries"], 5)
        self.assertGreaterEqual(stats["session_evictions"], 1)
        self.assertFalse(Path(giant_victim["blob_path"]).exists())
        self.assertFalse(self.cache.get(cache_key=giant_victim["cache_key"])["hit"])
        self.assertTrue(self.cache.get(tool_name="read_pinned", args={"id": 0})["hit"])

    def test_mcp_server_tools_end_to_end(self) -> None:
        orig_service = mcp_server._service
        orig_cache = mcp_server._tool_cache
        mcp_dir = self.tmp_dir / "mcp_data"
        service = CrossMemoryService(data_dir=mcp_dir)
        try:
            mcp_server._service = service
            mcp_server._tool_cache = None

            put_out = mcp_server.tool_cache_put(
                tool_name="fetch_spec",
                server_name="github",
                args={"pr": 42, "repo": "cross-memory"},
                content="PR #42 adds 2-tier tool caching.",
                workspace="/ws",
            )
            self.assertTrue(put_out["stored"])

            get_out = mcp_server.tool_cache_get(
                tool_name="fetch_spec",
                server_name="github",
                args={"repo": "cross-memory", "pr": 42},
                workspace="/ws",
            )
            self.assertTrue(get_out["hit"])
            self.assertEqual(get_out["payload_text"], "PR #42 adds 2-tier tool caching.")

            stats_out = mcp_server.tool_cache_stats()
            self.assertEqual(stats_out["total_entries"], 1)
            self.assertEqual(stats_out["session_hits"], 1)
        finally:
            service.close()
            mcp_server._service = orig_service
            mcp_server._tool_cache = orig_cache


if __name__ == "__main__":
    unittest.main(verbosity=2)
