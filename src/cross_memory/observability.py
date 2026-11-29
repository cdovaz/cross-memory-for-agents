"""Observability log for all agent and subagent commands, functions, and tool calls."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cross_memory.config import get_data_dir


def get_observability_dir(data_dir: Path | None = None) -> Path:
    obs_dir = (data_dir or get_data_dir()) / "observability"
    obs_dir.mkdir(parents=True, exist_ok=True)
    return obs_dir


def log_agent_action(
    *,
    agente: str,
    action_type: str,
    name: str,
    args: dict[str, Any] | None = None,
    result_summary: str = "",
    status: str = "ok",
    session_id: str = "",
    workspace: str = "",
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Append a structured command/function/tool call record to observability JSONL."""
    obs_dir = get_observability_dir(data_dir)
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    entry = {
        "ts": ts,
        "agente": agente,
        "action_type": action_type,
        "name": name,
        "args": args or {},
        "result_summary": result_summary,
        "status": status,
        "session_id": session_id,
        "workspace": workspace,
    }
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    global_log = obs_dir / "actions.jsonl"
    agent_log = obs_dir / f"{agente}.jsonl"
    with global_log.open("a", encoding="utf-8") as f:
        f.write(line)
    with agent_log.open("a", encoding="utf-8") as f:
        f.write(line)
    return {"logged": True, "ts": ts, "global_log": str(global_log), "agent_log": str(agent_log)}


def query_agent_actions(
    *,
    agente: str | None = None,
    action_type: str | None = None,
    limit: int = 20,
    data_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Query recent agent/subagent actions from observability logs."""
    obs_dir = get_observability_dir(data_dir)
    target = obs_dir / f"{agente}.jsonl" if agente else obs_dir / "actions.jsonl"
    if not target.exists():
        return []

    rows: list[dict[str, Any]] = []
    for raw in target.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if action_type and item.get("action_type") != action_type:
            continue
        rows.append(item)

    return list(reversed(rows[-limit:]))
