"""SQLite + FTS5 + sqlite-vec storage layer with labeled vector clusters."""

import json
import sqlite3
import struct
from pathlib import Path
from typing import Any

import sqlite_vec

from cross_memory.embedder import EMBEDDING_DIM


def _serialize_f32(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


def connect_db(db_path: Path) -> sqlite3.Connection:
    """Open SQLite connection tuned for fast concurrent reads."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA mmap_size=268435456;")
    conn.execute("PRAGMA cache_size=-64000;")
    return conn


def init_schema(conn: sqlite3.Connection, dim: int = EMBEDDING_DIM) -> None:
    """Initialize tables for labeled clusters, memories, FTS5, and vec0."""
    conn.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS clusters (
            label TEXT PRIMARY KEY,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS memories (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            cluster_label TEXT NOT NULL,
            agent TEXT NOT NULL,
            vector_text TEXT NOT NULL,
            payload_kv TEXT NOT NULL DEFAULT '{{}}',
            md_path TEXT NOT NULL,
            workspace TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (cluster_label) REFERENCES clusters(label)
        );

        CREATE INDEX IF NOT EXISTS idx_memories_cluster ON memories(cluster_label);
        CREATE INDEX IF NOT EXISTS idx_memories_agent ON memories(agent);

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            cluster_label,
            vector_text,
            payload_kv,
            content='memories',
            content_rowid='rowid',
            tokenize='unicode61 remove_diacritics 2'
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
            embedding float[{dim}]
        );
        """
    )
    init_tool_cache_schema(conn)


def init_tool_cache_schema(conn: sqlite3.Connection) -> None:
    """Initialize 2-tier tool_cache table, FTS5 index, and synchronization triggers."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS tool_cache (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            cache_key TEXT NOT NULL UNIQUE,
            tier TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            server_name TEXT NOT NULL DEFAULT '',
            workspace TEXT NOT NULL DEFAULT '',
            args_json TEXT NOT NULL DEFAULT '{}',
            classification TEXT NOT NULL DEFAULT 'INFORMATIONAL',
            ttl_policy TEXT NOT NULL DEFAULT 'session',
            ttl_seconds INTEGER,
            pinned INTEGER NOT NULL DEFAULT 0,
            payload_text TEXT NOT NULL DEFAULT '',
            summary_text TEXT NOT NULL DEFAULT '',
            blob_path TEXT NOT NULL DEFAULT '',
            source_path TEXT NOT NULL DEFAULT '',
            byte_size INTEGER NOT NULL DEFAULT 0,
            fingerprint TEXT NOT NULL DEFAULT '',
            hit_count INTEGER NOT NULL DEFAULT 0,
            value_score REAL NOT NULL DEFAULT 0.0,
            created_at REAL NOT NULL,
            last_accessed_at REAL NOT NULL,
            expires_at REAL
        );

        CREATE INDEX IF NOT EXISTS idx_tool_cache_key ON tool_cache(cache_key);
        CREATE INDEX IF NOT EXISTS idx_tool_cache_tier ON tool_cache(tier);
        CREATE INDEX IF NOT EXISTS idx_tool_cache_expires ON tool_cache(expires_at);
        CREATE INDEX IF NOT EXISTS idx_tool_cache_tool ON tool_cache(tool_name, server_name);

        CREATE VIRTUAL TABLE IF NOT EXISTS tool_cache_fts USING fts5(
            tool_name,
            server_name,
            summary_text,
            payload_text,
            content='tool_cache',
            content_rowid='rowid',
            tokenize='unicode61 remove_diacritics 2'
        );

        CREATE TRIGGER IF NOT EXISTS tool_cache_ai AFTER INSERT ON tool_cache BEGIN
            INSERT INTO tool_cache_fts(rowid, tool_name, server_name, summary_text, payload_text)
            VALUES (new.rowid, new.tool_name, new.server_name, new.summary_text, new.payload_text);
        END;

        CREATE TRIGGER IF NOT EXISTS tool_cache_ad AFTER DELETE ON tool_cache BEGIN
            INSERT INTO tool_cache_fts(tool_cache_fts, rowid, tool_name, server_name, summary_text, payload_text)
            VALUES ('delete', old.rowid, old.tool_name, old.server_name, old.summary_text, old.payload_text);
        END;

        CREATE TRIGGER IF NOT EXISTS tool_cache_au AFTER UPDATE ON tool_cache BEGIN
            INSERT INTO tool_cache_fts(tool_cache_fts, rowid, tool_name, server_name, summary_text, payload_text)
            VALUES ('delete', old.rowid, old.tool_name, old.server_name, old.summary_text, old.payload_text);
            INSERT INTO tool_cache_fts(rowid, tool_name, server_name, summary_text, payload_text)
            VALUES (new.rowid, new.tool_name, new.server_name, new.summary_text, new.payload_text);
        END;
        """
    )
    conn.commit()


def insert_memory(
    conn: sqlite3.Connection,
    *,
    memory_id: str,
    cluster_label: str,
    agent: str,
    vector_text: str,
    payload_kv: dict[str, Any],
    md_path: str,
    workspace: str,
    created_at: str,
    embedding: list[float],
) -> int:
    """Insert cluster (if new), memory row, FTS5 entry, and vector."""
    payload_json = json.dumps(payload_kv, ensure_ascii=False)
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO clusters (label, created_at) VALUES (?, ?)",
            (cluster_label, created_at),
        )
        cur = conn.execute(
            """
            INSERT INTO memories (id, cluster_label, agent, vector_text, payload_kv, md_path, workspace, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (memory_id, cluster_label, agent, vector_text, payload_json, md_path, workspace, created_at),
        )
        rowid = cur.lastrowid
        assert rowid is not None

        conn.execute(
            "INSERT INTO memories_fts (rowid, cluster_label, vector_text, payload_kv) VALUES (?, ?, ?, ?)",
            (rowid, cluster_label, vector_text, payload_json),
        )
        conn.execute(
            "INSERT INTO memories_vec (rowid, embedding) VALUES (?, ?)",
            (rowid, _serialize_f32(embedding)),
        )
    return rowid


def list_clusters(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all labeled clusters with memory counts."""
    rows = conn.execute(
        """
        SELECT c.label, c.description, c.created_at, COUNT(m.rowid) AS count
        FROM clusters c
        LEFT JOIN memories m ON m.cluster_label = c.label
        GROUP BY c.label
        ORDER BY count DESC, c.label ASC
        """
    ).fetchall()
    return [dict(r) for r in rows]


def hybrid_search(
    conn: sqlite3.Connection,
    *,
    query: str,
    query_embedding: list[float],
    cluster_label: str | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Fast hybrid search combining sqlite-vec and FTS5 via Reciprocal Rank Fusion."""
    k_candidates = max(limit * 4, 20)
    rrf_k = 60
    scores: dict[int, float] = {}

    vec_rows = conn.execute(
        """
        SELECT rowid, distance
        FROM memories_vec
        WHERE embedding MATCH ? AND k = ?
        ORDER BY distance
        """,
        (_serialize_f32(query_embedding), k_candidates),
    ).fetchall()
    for rank, row in enumerate(vec_rows, start=1):
        rid = int(row["rowid"])
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rank)

    try:
        fts_rows = conn.execute(
            """
            SELECT rowid, rank
            FROM memories_fts
            WHERE memories_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (query, k_candidates),
        ).fetchall()
        for rank, row in enumerate(fts_rows, start=1):
            rid = int(row["rowid"])
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rank)
    except sqlite3.OperationalError:
        pass

    if not scores:
        return []

    ranked_ids = sorted(scores.keys(), key=lambda r: scores[r], reverse=True)
    placeholders = ",".join("?" for _ in ranked_ids)
    sql = f"SELECT * FROM memories WHERE rowid IN ({placeholders})"
    params: list[Any] = list(ranked_ids)
    if cluster_label:
        sql += " AND cluster_label = ?"
        params.append(cluster_label)

    rows_by_id = {int(r["rowid"]): dict(r) for r in conn.execute(sql, params).fetchall()}
    results: list[dict[str, Any]] = []
    for rid in ranked_ids:
        if rid in rows_by_id:
            item = rows_by_id[rid]
            item["payload_kv"] = json.loads(item["payload_kv"])
            item["score"] = round(scores[rid], 6)
            results.append(item)
            if len(results) >= limit:
                break
    return results
