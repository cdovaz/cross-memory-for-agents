"""Search past conversation history (history.jsonl, brain/*.md, and traces/*.jsonl)."""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from cross_memory.config import get_data_dir


def _default_antigravity_dir() -> Path:
    return Path.home() / ".gemini" / "antigravity-cli"


def _normalize_workspace(workspace: str) -> str:
    return workspace.strip().replace("\\", "/").rstrip("/").lower()


def _normalize_agent(agent: str) -> str:
    return agent.strip().lower()


def _parse_timestamp_ms(value: Any, fallback_path: Path | None = None) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Heuristic: values < 1e12 are epoch seconds; >= 1e12 are epoch milliseconds.
        return int(value * 1000) if value < 1_000_000_000_000 else int(value)
    if isinstance(value, str) and value.strip():
        try:
            return int(datetime.fromisoformat(value.strip()).timestamp() * 1000)
        except ValueError:
            pass
    if fallback_path is not None:
        try:
            return int(fallback_path.stat().st_mtime * 1000)
        except OSError:
            pass
    return 0


def _matches_filters(
    *,
    item_workspace: str,
    item_agente: str,
    norm_workspace: str | None,
    norm_agente: str | None,
) -> bool:
    if norm_workspace is not None:
        if not item_workspace or _normalize_workspace(item_workspace) != norm_workspace:
            return False
    if norm_agente is not None:
        if not item_agente or _normalize_agent(item_agente) != norm_agente:
            return False
    return True


def _extract_trace_text(entry: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("event", "action_type", "name", "tool_name", "branch", "message", "prompt", "text", "summary", "result_summary"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    payload = entry.get("payload")
    if isinstance(payload, str) and payload.strip():
        parts.append(payload.strip())
    elif isinstance(payload, (dict, list)) and payload:
        parts.append(json.dumps(payload, ensure_ascii=False))
    args = entry.get("args")
    if isinstance(args, str) and args.strip():
        parts.append(args.strip())
    elif isinstance(args, (dict, list)) and args:
        parts.append(json.dumps(args, ensure_ascii=False))
    return " ".join(parts)


def _score_text(text: str, query_lower: str, tokens: list[str]) -> int:
    lowered = text.lower()
    score = 0
    if query_lower in lowered:
        score += 10
    for tok in tokens:
        if tok in lowered:
            score += 2
    return score


def _snippet(text: str, query_lower: str, tokens: list[str], max_len: int = 240) -> str:
    if not query_lower:
        return text[:max_len].strip()
    lowered = text.lower()
    idx = lowered.find(query_lower)
    if idx == -1:
        for tok in tokens:
            idx = lowered.find(tok)
            if idx != -1:
                break
    if idx == -1:
        return text[:max_len].strip()
    start = max(0, idx - 60)
    end = min(len(text), idx + max_len - 60)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def search_conversations(
    query: str,
    *,
    limit: int = 10,
    workspace: str | None = None,
    agente: str | None = None,
    history_path: Path | None = None,
    brain_dir: Path | None = None,
    traces_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Search user prompts (history.jsonl), brain artifacts (brain/*.md), and hook traces (traces/*.jsonl)."""
    if limit <= 0:
        return []

    query_clean = query.strip()
    norm_workspace = _normalize_workspace(workspace) if workspace and workspace.strip() else None
    norm_agente = _normalize_agent(agente) if agente and agente.strip() else None

    if not query_clean and norm_workspace is None and norm_agente is None:
        return []

    query_lower = query_clean.lower()
    tokens = [t for t in re.split(r"\s+", query_lower) if len(t) >= 2] if query_clean else []
    base_dir = _default_antigravity_dir()
    hist_file = history_path or (base_dir / "history.jsonl")
    brain_root = brain_dir or (base_dir / "brain")
    traces_root = traces_dir or (get_data_dir() / "traces")

    results: list[dict[str, Any]] = []
    conv_workspaces: dict[str, str] = {}

    if hist_file.exists():
        try:
            with hist_file.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    conv_id = str(entry.get("conversationId") or "")
                    entry_ws = str(entry.get("workspace") or "")
                    if conv_id and entry_ws and conv_id not in conv_workspaces:
                        conv_workspaces[conv_id] = entry_ws

                    display = entry.get("display", "")
                    if not isinstance(display, str) or not display:
                        continue
                    entry_agente = str(entry.get("agente") or entry.get("agent") or "antigravity-cli")
                    if not _matches_filters(
                        item_workspace=entry_ws,
                        item_agente=entry_agente,
                        norm_workspace=norm_workspace,
                        norm_agente=norm_agente,
                    ):
                        continue
                    score = _score_text(display, query_lower, tokens) if query_clean else 1
                    if score > 0:
                        results.append(
                            {
                                "source": "user_prompt",
                                "conversation_id": conv_id,
                                "workspace": entry_ws,
                                "agente": entry_agente,
                                "timestamp": _parse_timestamp_ms(entry.get("timestamp", 0)),
                                "snippet": _snippet(display, query_lower, tokens),
                                "score": score,
                            }
                        )
        except OSError:
            pass

    if brain_root.exists():
        for conv_dir in brain_root.iterdir():
            if not conv_dir.is_dir():
                continue
            conv_ws = conv_workspaces.get(conv_dir.name, "")
            entry_agente = "antigravity-cli"
            if not _matches_filters(
                item_workspace=conv_ws,
                item_agente=entry_agente,
                norm_workspace=norm_workspace,
                norm_agente=norm_agente,
            ):
                continue
            for md_file in conv_dir.glob("*.md"):
                try:
                    content = md_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                score = _score_text(content, query_lower, tokens) if query_clean else 1
                if score > 0:
                    results.append(
                        {
                            "source": "agent_artifact",
                            "conversation_id": conv_dir.name,
                            "workspace": conv_ws,
                            "agente": entry_agente,
                            "file": str(md_file),
                            "timestamp": _parse_timestamp_ms(None, fallback_path=md_file),
                            "snippet": _snippet(content, query_lower, tokens),
                            "score": score,
                        }
                    )

    if traces_root.exists():
        for trace_file in traces_root.glob("*.jsonl"):
            if not trace_file.is_file():
                continue
            try:
                with trace_file.open("r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(entry, dict):
                            continue
                        entry_ws = str(entry.get("workspace") or "")
                        entry_agente = str(entry.get("agente") or entry.get("agent") or "")
                        if not _matches_filters(
                            item_workspace=entry_ws,
                            item_agente=entry_agente,
                            norm_workspace=norm_workspace,
                            norm_agente=norm_agente,
                        ):
                            continue
                        searchable = _extract_trace_text(entry)
                        if not searchable:
                            continue
                        score = _score_text(searchable, query_lower, tokens) if query_clean else 1
                        if score > 0:
                            session_id = str(
                                entry.get("session_id")
                                or entry.get("conversation_id")
                                or trace_file.stem
                            )
                            results.append(
                                {
                                    "source": "agent_trace",
                                    "conversation_id": session_id,
                                    "session_id": session_id,
                                    "workspace": entry_ws,
                                    "agente": entry_agente,
                                    "event": str(entry.get("event") or entry.get("action_type") or ""),
                                    "branch": str(entry.get("branch") or ""),
                                    "file": str(trace_file),
                                    "timestamp": _parse_timestamp_ms(
                                        entry.get("ts") if entry.get("ts") is not None else entry.get("timestamp"),
                                        fallback_path=trace_file,
                                    ),
                                    "snippet": _snippet(searchable, query_lower, tokens),
                                    "score": score,
                                }
                            )
            except OSError:
                continue

    results.sort(key=lambda r: (r["score"], r.get("timestamp", 0)), reverse=True)
    return results[:limit]
