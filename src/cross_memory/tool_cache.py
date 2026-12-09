"""2-tier Tool Cache inspired by ToolCaching (arXiv:2601.15335)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cross_memory.context_optimizer import optimize_context
from cross_memory.db import init_tool_cache_schema

TIER_GIANT_FILE = "giant_file"
TIER_MCP_OUTPUT = "mcp_output"

CLASSIFICATION_INFORMATIONAL = "INFORMATIONAL"
CLASSIFICATION_COMMAND = "COMMAND"

TTL_POLICIES: dict[str, int | None] = {
    "ephemeral": 300,
    "session": 14400,
    "pinned": None,
}

DEFAULT_GIANT_THRESHOLD_BYTES = 8192
DEFAULT_MAX_ENTRIES = 500
DEFAULT_SUMMARY_MAX_TOKENS = 400

_READ_ONLY_VERBS = frozenset(
    {
        "read",
        "get",
        "list",
        "ls",
        "search",
        "find",
        "fetch",
        "query",
        "inspect",
        "describe",
        "stat",
        "show",
        "view",
        "cat",
        "glob",
        "grep",
        "rg",
        "check",
        "status",
        "diff",
        "log",
        "count",
        "lookup",
    }
)

_COMMAND_VERBS = frozenset(
    {
        "run",
        "exec",
        "execute",
        "shell",
        "bash",
        "powershell",
        "cmd",
        "write",
        "edit",
        "delete",
        "remove",
        "rm",
        "create",
        "update",
        "insert",
        "upsert",
        "put",
        "post",
        "patch",
        "send",
        "apply",
        "commit",
        "push",
        "install",
        "uninstall",
        "kill",
        "restart",
        "start",
        "stop",
        "deploy",
        "save",
        "append",
        "overwrite",
        "drop",
        "truncate",
        "mkdir",
        "rmdir",
        "mv",
        "cp",
        "chmod",
        "chown",
    }
)


def canonicalize_args(args: Any) -> str:
    """Serialize call arguments into an order-invariant JSON string."""
    normalized = args if args is not None else {}
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def build_cache_key(
    tool_name: str,
    server_name: str = "",
    args: Any = None,
    workspace: str = "",
) -> str:
    """Build an order-invariant SHA-256 key from (tool_name, server_name, args, workspace)."""
    payload = {
        "tool_name": tool_name.strip(),
        "server_name": server_name.strip(),
        "args": args if args is not None else {},
        "workspace": workspace.strip(),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def classify_tool_call(
    tool_name: str,
    server_name: str = "",
    args: Any = None,
    classification: str | None = None,
) -> str:
    """Classify a tool call as INFORMATIONAL or COMMAND (COMMAND never persists)."""
    if classification is not None:
        normalized = classification.strip().upper()
        if normalized not in (CLASSIFICATION_INFORMATIONAL, CLASSIFICATION_COMMAND):
            raise ValueError(
                f"Invalid classification {classification!r}; expected INFORMATIONAL or COMMAND."
            )
        return normalized

    _ = server_name, args
    tokens = [tok.lower() for tok in re.split(r"[_\-./:\s]+", tool_name.strip()) if tok]
    if not tokens:
        return CLASSIFICATION_INFORMATIONAL

    first = tokens[0]
    if first in _COMMAND_VERBS:
        return CLASSIFICATION_COMMAND
    if first not in _READ_ONLY_VERBS and any(tok in _COMMAND_VERBS for tok in tokens):
        return CLASSIFICATION_COMMAND
    return CLASSIFICATION_INFORMATIONAL


def compute_content_sha256(content: str | bytes) -> str:
    """Compute SHA-256 hex digest for text or bytes."""
    data = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(data).hexdigest()


def compute_file_fingerprint(file_path: str | Path, include_sha256: bool = True) -> str:
    """Compute a deterministic file fingerprint from mtime_ns, size, and optional sha256."""
    path = Path(file_path)
    if not path.is_file():
        return ""
    stat = path.stat()
    parts: dict[str, Any] = {
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
    }
    if include_sha256:
        hasher = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
        parts["sha256"] = hasher.hexdigest()
    return json.dumps(parts, sort_keys=True, separators=(",", ":"))


def compute_value_score(
    byte_size: int,
    hit_count: int,
    last_accessed_at: float,
    now: float,
    max_byte_size: int = 65536,
) -> float:
    """Compute ToolCaching utility score v_i penalizing NormSize and staleness."""
    hits = max(0, hit_count) + 1
    age_hours = max(0.0, (now - last_accessed_at) / 3600.0)
    recency_factor = 1.0 / (1.0 + age_hours)
    norm_size = min(1.0, max(0, byte_size) / max(1, max_byte_size))
    score = (math.log1p(hits) * recency_factor) / (1.0 + norm_size)
    return round(score, 6)


class ToolCache:
    """2-tier SQLite + FTS5 + blob cache for tool outputs and giant files."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        data_dir: Path,
        *,
        giant_threshold_bytes: int = DEFAULT_GIANT_THRESHOLD_BYTES,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        summary_max_tokens: int = DEFAULT_SUMMARY_MAX_TOKENS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.conn = conn
        self.data_dir = Path(data_dir)
        self.blobs_dir = self.data_dir / "cache" / "blobs"
        self.giant_threshold_bytes = max(1, int(giant_threshold_bytes))
        self.max_entries = max(1, int(max_entries))
        self.summary_max_tokens = max(16, int(summary_max_tokens))
        self._clock = clock or time.time

        self._session_hits = 0
        self._session_misses = 0
        self._session_evictions = 0
        self._session_invalidations = 0

        init_tool_cache_schema(self.conn)

    def _now(self) -> float:
        return float(self._clock())

    def _remove_blob_if_exists(self, blob_path: str) -> None:
        if not blob_path:
            return
        path = Path(blob_path)
        if path.is_file():
            path.unlink()

    def _delete_entry(self, cache_key: str, blob_path: str = "") -> None:
        if not blob_path:
            row = self.conn.execute(
                "SELECT blob_path FROM tool_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is not None:
                blob_path = str(row["blob_path"] or "")
        with self.conn:
            self.conn.execute("DELETE FROM tool_cache WHERE cache_key = ?", (cache_key,))
        self._remove_blob_if_exists(blob_path)

    def _resolve_ttl(self, ttl_policy: str, pinned: bool) -> tuple[str, int | None, bool]:
        if pinned:
            return "pinned", None, True
        normalized = ttl_policy.strip().lower()
        if normalized not in TTL_POLICIES:
            valid = ", ".join(sorted(TTL_POLICIES))
            raise ValueError(f"Invalid ttl_policy {ttl_policy!r}; expected one of: {valid}.")
        ttl_seconds = TTL_POLICIES[normalized]
        return normalized, ttl_seconds, normalized == "pinned"

    def _resolve_fingerprint(self, content: str, byte_size: int, source_path: str, fingerprint: str) -> str:
        if fingerprint:
            return fingerprint
        if source_path:
            file_fp = compute_file_fingerprint(source_path)
            if file_fp:
                return file_fp
        return json.dumps(
            {"size": byte_size, "sha256": compute_content_sha256(content)},
            sort_keys=True,
            separators=(",", ":"),
        )

    def put(
        self,
        *,
        tool_name: str,
        content: str,
        server_name: str = "",
        args: Any = None,
        workspace: str = "",
        ttl_policy: str = "session",
        classification: str | None = None,
        pinned: bool = False,
        tier: str | None = None,
        source_path: str = "",
        fingerprint: str = "",
        summary_query: str = "",
    ) -> dict[str, Any]:
        """Store an informational tool output in tier 1 (giant_file) or tier 2 (mcp_output)."""
        cache_key = build_cache_key(tool_name, server_name=server_name, args=args, workspace=workspace)
        resolved_class = classify_tool_call(
            tool_name, server_name=server_name, args=args, classification=classification
        )
        if resolved_class == CLASSIFICATION_COMMAND:
            return {
                "stored": False,
                "cache_key": cache_key,
                "classification": CLASSIFICATION_COMMAND,
                "ttl_seconds": 0,
                "reason": "command_not_cached",
            }

        policy_name, ttl_seconds, is_pinned = self._resolve_ttl(ttl_policy, pinned)
        encoded_bytes = content.encode("utf-8")
        byte_size = len(encoded_bytes)

        if tier is not None:
            resolved_tier = tier.strip().lower()
            if resolved_tier not in (TIER_GIANT_FILE, TIER_MCP_OUTPUT):
                raise ValueError(f"Invalid tier {tier!r}; expected {TIER_GIANT_FILE!r} or {TIER_MCP_OUTPUT!r}.")
        else:
            resolved_tier = TIER_GIANT_FILE if byte_size > self.giant_threshold_bytes else TIER_MCP_OUTPUT

        digest = optimize_context(
            text=content,
            query=summary_query,
            max_tokens=self.summary_max_tokens,
        )
        summary_text = str(digest.get("optimized_text", "") or content[:512])
        resolved_fp = self._resolve_fingerprint(content, byte_size, source_path, fingerprint)

        existing = self.conn.execute(
            "SELECT blob_path FROM tool_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        old_blob_path = str(existing["blob_path"] or "") if existing is not None else ""

        blob_path = ""
        payload_text = content
        if resolved_tier == TIER_GIANT_FILE:
            self.blobs_dir.mkdir(parents=True, exist_ok=True)
            blob_file = self.blobs_dir / f"{cache_key}.txt"
            blob_file.write_text(content, encoding="utf-8")
            blob_path = str(blob_file)
            payload_text = ""
        elif old_blob_path:
            self._remove_blob_if_exists(old_blob_path)

        now = self._now()
        expires_at = None if ttl_seconds is None else now + ttl_seconds
        value_score = compute_value_score(
            byte_size=byte_size,
            hit_count=0,
            last_accessed_at=now,
            now=now,
            max_byte_size=max(byte_size, self.giant_threshold_bytes),
        )
        args_json = canonicalize_args(args)

        with self.conn:
            self.conn.execute(
                """
                INSERT INTO tool_cache (
                    cache_key, tier, tool_name, server_name, workspace, args_json,
                    classification, ttl_policy, ttl_seconds, pinned,
                    payload_text, summary_text, blob_path, source_path,
                    byte_size, fingerprint, hit_count, value_score,
                    created_at, last_accessed_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    tier = excluded.tier,
                    tool_name = excluded.tool_name,
                    server_name = excluded.server_name,
                    workspace = excluded.workspace,
                    args_json = excluded.args_json,
                    classification = excluded.classification,
                    ttl_policy = excluded.ttl_policy,
                    ttl_seconds = excluded.ttl_seconds,
                    pinned = excluded.pinned,
                    payload_text = excluded.payload_text,
                    summary_text = excluded.summary_text,
                    blob_path = excluded.blob_path,
                    source_path = excluded.source_path,
                    byte_size = excluded.byte_size,
                    fingerprint = excluded.fingerprint,
                    hit_count = 0,
                    value_score = excluded.value_score,
                    created_at = excluded.created_at,
                    last_accessed_at = excluded.last_accessed_at,
                    expires_at = excluded.expires_at
                """,
                (
                    cache_key,
                    resolved_tier,
                    tool_name.strip(),
                    server_name.strip(),
                    workspace.strip(),
                    args_json,
                    resolved_class,
                    policy_name,
                    ttl_seconds,
                    1 if is_pinned else 0,
                    payload_text,
                    summary_text,
                    blob_path,
                    source_path,
                    byte_size,
                    resolved_fp,
                    value_score,
                    now,
                    now,
                    expires_at,
                ),
            )

        self.prune()
        return {
            "stored": True,
            "cache_key": cache_key,
            "tier": resolved_tier,
            "classification": resolved_class,
            "ttl_policy": policy_name,
            "ttl_seconds": ttl_seconds,
            "pinned": is_pinned,
            "byte_size": byte_size,
            "summary_text": summary_text,
            "blob_path": blob_path,
            "fingerprint": resolved_fp,
            "value_score": value_score,
            "expires_at": expires_at,
        }

    def get(
        self,
        *,
        tool_name: str = "",
        server_name: str = "",
        args: Any = None,
        workspace: str = "",
        cache_key: str | None = None,
        fingerprint: str | None = None,
        source_path: str | None = None,
        include_blob: bool = False,
    ) -> dict[str, Any]:
        """Lookup a cached entry by cache_key or canonical (tool_name, server_name, args, workspace)."""
        resolved_key = cache_key or build_cache_key(
            tool_name, server_name=server_name, args=args, workspace=workspace
        )
        row = self.conn.execute(
            "SELECT * FROM tool_cache WHERE cache_key = ?",
            (resolved_key,),
        ).fetchone()
        if row is None:
            self._session_misses += 1
            return {"hit": False, "cache_key": resolved_key, "reason": "not_found"}

        now = self._now()
        is_pinned = bool(row["pinned"])
        expires_at = row["expires_at"]
        blob_path = str(row["blob_path"] or "")

        if not is_pinned and expires_at is not None and now >= float(expires_at):
            self._delete_entry(resolved_key, blob_path=blob_path)
            self._session_misses += 1
            self._session_invalidations += 1
            return {
                "hit": False,
                "cache_key": resolved_key,
                "invalidated": True,
                "reason": "expired",
            }

        stored_fp = str(row["fingerprint"] or "")
        if fingerprint is not None and fingerprint != stored_fp:
            self._delete_entry(resolved_key, blob_path=blob_path)
            self._session_misses += 1
            self._session_invalidations += 1
            return {
                "hit": False,
                "cache_key": resolved_key,
                "invalidated": True,
                "reason": "fingerprint_mismatch",
            }

        effective_source = source_path if source_path is not None else str(row["source_path"] or "")
        if effective_source:
            current_fp = compute_file_fingerprint(effective_source)
            if current_fp != stored_fp:
                self._delete_entry(resolved_key, blob_path=blob_path)
                self._session_misses += 1
                self._session_invalidations += 1
                return {
                    "hit": False,
                    "cache_key": resolved_key,
                    "invalidated": True,
                    "reason": "fingerprint_mismatch",
                }

        payload_text = str(row["payload_text"] or "")
        if row["tier"] == TIER_GIANT_FILE:
            blob_file = Path(blob_path) if blob_path else None
            if blob_file is None or not blob_file.is_file():
                self._delete_entry(resolved_key, blob_path=blob_path)
                self._session_misses += 1
                self._session_invalidations += 1
                return {
                    "hit": False,
                    "cache_key": resolved_key,
                    "invalidated": True,
                    "reason": "blob_missing",
                }
            if include_blob:
                payload_text = blob_file.read_text(encoding="utf-8")

        new_hits = int(row["hit_count"]) + 1
        new_score = compute_value_score(
            byte_size=int(row["byte_size"]),
            hit_count=new_hits,
            last_accessed_at=now,
            now=now,
            max_byte_size=max(int(row["byte_size"]), self.giant_threshold_bytes),
        )
        with self.conn:
            self.conn.execute(
                """
                UPDATE tool_cache
                SET hit_count = ?, last_accessed_at = ?, value_score = ?
                WHERE cache_key = ?
                """,
                (new_hits, now, new_score, resolved_key),
            )

        self._session_hits += 1
        return {
            "hit": True,
            "cache_key": resolved_key,
            "tier": row["tier"],
            "tool_name": row["tool_name"],
            "server_name": row["server_name"],
            "workspace": row["workspace"],
            "classification": row["classification"],
            "ttl_policy": row["ttl_policy"],
            "ttl_seconds": row["ttl_seconds"],
            "pinned": is_pinned,
            "summary_text": row["summary_text"],
            "payload_text": payload_text,
            "blob_path": blob_path,
            "source_path": str(row["source_path"] or ""),
            "byte_size": int(row["byte_size"]),
            "fingerprint": stored_fp,
            "hit_count": new_hits,
            "value_score": new_score,
            "created_at": float(row["created_at"]),
            "last_accessed_at": now,
            "expires_at": float(expires_at) if expires_at is not None else None,
        }

    def search(self, query: str, *, tier: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        """Full-text search across cached summaries and hot payloads via FTS5."""
        self.prune()
        if not query.strip():
            return []

        sql = """
            SELECT tc.cache_key, tc.tier, tc.tool_name, tc.server_name, tc.workspace,
                   tc.ttl_policy, tc.pinned, tc.summary_text, tc.blob_path,
                   tc.byte_size, tc.hit_count, tc.value_score, tc.expires_at
            FROM tool_cache_fts fts
            JOIN tool_cache tc ON tc.rowid = fts.rowid
            WHERE tool_cache_fts MATCH ?
        """
        params: list[Any] = [query]
        if tier is not None:
            sql += " AND tc.tier = ?"
            params.append(tier)
        sql += " ORDER BY fts.rank, tc.value_score DESC LIMIT ?"
        params.append(max(1, limit))

        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []

        return [
            {
                "cache_key": r["cache_key"],
                "tier": r["tier"],
                "tool_name": r["tool_name"],
                "server_name": r["server_name"],
                "workspace": r["workspace"],
                "ttl_policy": r["ttl_policy"],
                "pinned": bool(r["pinned"]),
                "summary_text": r["summary_text"],
                "blob_path": r["blob_path"],
                "byte_size": int(r["byte_size"]),
                "hit_count": int(r["hit_count"]),
                "value_score": float(r["value_score"]),
                "expires_at": float(r["expires_at"]) if r["expires_at"] is not None else None,
            }
            for r in rows
        ]

    def invalidate(self, cache_key: str) -> bool:
        """Manually invalidate a cache entry and its blob file if present."""
        row = self.conn.execute(
            "SELECT blob_path FROM tool_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return False
        self._delete_entry(cache_key, blob_path=str(row["blob_path"] or ""))
        self._session_invalidations += 1
        return True

    def prune(self) -> dict[str, int]:
        """Remove expired entries and evict lowest-value non-pinned entries above max_entries."""
        now = self._now()
        expired_rows = self.conn.execute(
            """
            SELECT cache_key, blob_path
            FROM tool_cache
            WHERE pinned = 0 AND expires_at IS NOT NULL AND expires_at <= ?
            """,
            (now,),
        ).fetchall()

        expired_count = 0
        if expired_rows:
            keys = [r["cache_key"] for r in expired_rows]
            placeholders = ",".join("?" for _ in keys)
            with self.conn:
                self.conn.execute(
                    f"DELETE FROM tool_cache WHERE cache_key IN ({placeholders})",
                    keys,
                )
            for r in expired_rows:
                self._remove_blob_if_exists(str(r["blob_path"] or ""))
            expired_count = len(expired_rows)
            self._session_invalidations += expired_count

        total_row = self.conn.execute("SELECT COUNT(*) AS cnt FROM tool_cache").fetchone()
        total = int(total_row["cnt"]) if total_row is not None else 0
        evicted_count = 0

        if total > self.max_entries:
            candidates = self.conn.execute(
                """
                SELECT cache_key, byte_size, hit_count, last_accessed_at, created_at, blob_path
                FROM tool_cache
                WHERE pinned = 0
                """
            ).fetchall()
            if candidates:
                max_bytes = max(
                    [int(r["byte_size"]) for r in candidates] + [self.giant_threshold_bytes]
                )
                scored = [
                    (
                        compute_value_score(
                            byte_size=int(r["byte_size"]),
                            hit_count=int(r["hit_count"]),
                            last_accessed_at=float(r["last_accessed_at"]),
                            now=now,
                            max_byte_size=max_bytes,
                        ),
                        float(r["last_accessed_at"]),
                        float(r["created_at"]),
                        str(r["cache_key"]),
                        str(r["blob_path"] or ""),
                    )
                    for r in candidates
                ]
                scored.sort(key=lambda item: (item[0], item[1], item[2]))
                excess = total - self.max_entries
                victims = scored[:excess]
                victim_keys = [v[3] for v in victims]
                placeholders = ",".join("?" for _ in victim_keys)
                with self.conn:
                    self.conn.execute(
                        f"DELETE FROM tool_cache WHERE cache_key IN ({placeholders})",
                        victim_keys,
                    )
                for v in victims:
                    self._remove_blob_if_exists(v[4])
                evicted_count = len(victims)
                self._session_evictions += evicted_count

        return {"expired": expired_count, "evicted": evicted_count}

    def clear(self) -> int:
        """Delete all cache entries and blob files."""
        rows = self.conn.execute("SELECT blob_path FROM tool_cache").fetchall()
        with self.conn:
            self.conn.execute("DELETE FROM tool_cache")
        for r in rows:
            self._remove_blob_if_exists(str(r["blob_path"] or ""))
        return len(rows)

    def stats(self) -> dict[str, Any]:
        """Return cache utilization, tier breakdown, value stats, and session hit rate."""
        self.prune()
        summary = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_entries,
                COALESCE(SUM(pinned), 0) AS pinned_entries,
                COALESCE(SUM(byte_size), 0) AS total_bytes,
                COALESCE(SUM(hit_count), 0) AS total_hits_stored,
                COALESCE(AVG(value_score), 0.0) AS avg_value_score
            FROM tool_cache
            """
        ).fetchone()

        tier_rows = self.conn.execute(
            """
            SELECT tier, COUNT(*) AS count, COALESCE(SUM(byte_size), 0) AS bytes
            FROM tool_cache
            GROUP BY tier
            """
        ).fetchall()
        tiers = {r["tier"]: {"count": int(r["count"]), "bytes": int(r["bytes"])} for r in tier_rows}

        policy_rows = self.conn.execute(
            """
            SELECT ttl_policy, COUNT(*) AS count
            FROM tool_cache
            GROUP BY ttl_policy
            """
        ).fetchall()
        policies = {r["ttl_policy"]: int(r["count"]) for r in policy_rows}

        blob_files = list(self.blobs_dir.glob("*.txt")) if self.blobs_dir.exists() else []
        blob_disk_bytes = sum(p.stat().st_size for p in blob_files if p.is_file())

        total_lookups = self._session_hits + self._session_misses
        hit_rate = round(self._session_hits / total_lookups, 4) if total_lookups > 0 else 0.0

        return {
            "total_entries": int(summary["total_entries"]),
            "pinned_entries": int(summary["pinned_entries"]),
            "total_bytes": int(summary["total_bytes"]),
            "total_hits_stored": int(summary["total_hits_stored"]),
            "avg_value_score": round(float(summary["avg_value_score"]), 6),
            "tiers": tiers,
            "ttl_policies": policies,
            "blob_dir": str(self.blobs_dir),
            "blob_files_count": len(blob_files),
            "blob_disk_bytes": blob_disk_bytes,
            "max_entries": self.max_entries,
            "giant_threshold_bytes": self.giant_threshold_bytes,
            "session_hits": self._session_hits,
            "session_misses": self._session_misses,
            "session_evictions": self._session_evictions,
            "session_invalidations": self._session_invalidations,
            "hit_rate": hit_rate,
        }
