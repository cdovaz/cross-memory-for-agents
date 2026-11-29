"""Automated lifecycle hooks for origin-to-end session tracing and handoffs."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cross_memory.config import get_data_dir
from cross_memory.context_optimizer import optimize_context
from cross_memory.service import CrossMemoryService


def get_traces_dir(data_dir: Path | None = None) -> Path:
    traces_dir = (data_dir or get_data_dir()) / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    return traces_dir


def record_hook_event(
    *,
    event_type: str,
    agente: str,
    session_id: str,
    workspace: str = "",
    payload: dict[str, Any] | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Append an origin-to-end trace event and auto-compact on session_end."""
    traces_dir = get_traces_dir(data_dir)
    trace_file = traces_dir / f"{session_id}.jsonl"
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    entry = {
        "ts": ts,
        "event": event_type,
        "agente": agente,
        "session_id": session_id,
        "workspace": workspace,
        "payload": payload or {},
    }
    with trace_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    result: dict[str, Any] = {"trace_file": str(trace_file), "event": event_type}

    if event_type in ("session_end", "handoff"):
        lines = trace_file.read_text(encoding="utf-8", errors="replace").splitlines()
        raw_trace = "\n".join(lines)
        compacted = optimize_context(text=raw_trace, query=f"{agente} {workspace}", max_tokens=600)
        svc = CrossMemoryService(data_dir=data_dir)
        try:
            saved = svc.capture(
                agente=agente,
                cluster_label="handoffs",
                vector_text=f"Handoff sessao {session_id} ({agente}): {compacted['optimized_text'][:200]}",
                payload_kv={
                    "session_id": session_id,
                    "trace_file": str(trace_file),
                    "events_count": len(lines),
                    "compacted_trace": compacted["optimized_text"],
                },
                workspace=workspace,
            )
            result["handoff_memory_id"] = saved["id"]
        finally:
            svc.close()

    return result


def install_claude_hooks(settings_path: Path | None = None) -> Path:
    """Install cross-memory lifecycle hooks into Claude Code settings.json."""
    target = settings_path or (Path.home() / ".claude" / "settings.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}

    hooks = data.setdefault("hooks", {})
    hook_cmd = {
        "SessionStart": "cross-memory-hook --event session_start --agente claude-code",
        "UserPromptSubmit": "cross-memory-hook --event prompt --agente claude-code",
        "Stop": "cross-memory-hook --event session_end --agente claude-code",
    }
    for hook_name, cmd in hook_cmd.items():
        entries = hooks.setdefault(hook_name, [])
        if not any(isinstance(e, dict) and e.get("command") == cmd for e in entries):
            entries.append({"type": "command", "command": cmd})

    target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="cross-memory automated lifecycle hook")
    parser.add_argument("--event", required=True, choices=["session_start", "prompt", "tool_call", "session_end", "handoff"])
    parser.add_argument("--agente", default="claude-code")
    parser.add_argument("--session-id", default="default-session")
    parser.add_argument("--workspace", default="")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--install-claude", action="store_true", help="Install hooks into ~/.claude/settings.json")
    args = parser.parse_args()

    if args.install_claude:
        path = install_claude_hooks()
        print(json.dumps({"installed": str(path)}))
        return

    stdin_raw = sys.stdin.read().strip() if not sys.stdin.isatty() else ""
    payload: dict[str, Any] = {}
    if stdin_raw:
        try:
            payload = json.loads(stdin_raw)
        except json.JSONDecodeError:
            payload = {"raw": stdin_raw}

    res = record_hook_event(
        event_type=args.event,
        agente=args.agente,
        session_id=payload.get("session_id", args.session_id),
        workspace=payload.get("cwd", args.workspace),
        payload=payload,
        data_dir=args.data_dir,
    )
    print(json.dumps(res, ensure_ascii=False))
