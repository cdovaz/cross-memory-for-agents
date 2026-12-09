"""Automated lifecycle hooks for origin-to-end session tracing and handoffs."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cross_memory.config import get_data_dir, get_db_path
from cross_memory.context_optimizer import optimize_context
from cross_memory.service import CrossMemoryService


def normalize_workspace(workspace: str) -> str:
    """Normalize a workspace path/identifier for reliable matching across platforms."""
    cleaned = workspace.strip()
    if not cleaned:
        return ""
    return os.path.normcase(os.path.normpath(cleaned)).rstrip("\\/")


def _workspace_matches(candidate: str, target_norm: str) -> bool:
    if not target_norm:
        return True
    return normalize_workspace(candidate) == target_norm


def get_git_branch(workspace: str) -> str:
    """Return the active git branch for workspace, or '' if not a git repo."""
    cleaned = workspace.strip()
    if not cleaned:
        return ""
    ws_path = Path(cleaned)
    if not ws_path.is_dir():
        return ""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=ws_path,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def _extract_handoff_branch(handoff: dict[str, Any]) -> str:
    payload_kv = handoff.get("payload_kv") or {}
    if isinstance(payload_kv, dict) and payload_kv.get("branch"):
        return str(payload_kv["branch"]).strip()
    if handoff.get("branch"):
        return str(handoff["branch"]).strip()
    return ""


def _extract_handoff_summary(handoff: dict[str, Any], max_chars: int = 200) -> str:
    payload_kv = handoff.get("payload_kv") or {}
    raw = str(payload_kv.get("compacted_trace") or handoff.get("vector_text") or "")
    collapsed = " ".join(raw.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _read_latest_trace_handoff(
    traces_dir: Path,
    target_norm: str,
    exclude_session_id: str | None = None,
) -> dict[str, Any] | None:
    """Fallback: scan trace jsonl files when DB/embedder is unavailable."""
    if not traces_dir.exists():
        return None
    trace_files = sorted(traces_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for trace_file in trace_files:
        if exclude_session_id and trace_file.stem == exclude_session_id:
            continue
        lines = trace_file.read_text(encoding="utf-8", errors="replace").splitlines()
        parsed: list[dict[str, Any]] = []
        for line in lines:
            if not line.strip():
                continue
            try:
                parsed.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if not parsed:
            continue
        last_entry = parsed[-1]
        ws = str(last_entry.get("workspace", ""))
        if not _workspace_matches(ws, target_norm):
            continue
        branch = str(last_entry.get("branch") or "")
        if not branch:
            for item in reversed(parsed):
                if item.get("branch"):
                    branch = str(item["branch"])
                    break
        snippet = " | ".join(
            f"{e.get('event', '')}: {str(e.get('payload', ''))[:60]}" for e in parsed[-3:]
        )
        return {
            "agent": last_entry.get("agente", "unknown"),
            "workspace": ws,
            "branch": branch,
            "created_at": last_entry.get("ts", ""),
            "vector_text": snippet,
            "payload_kv": {
                "session_id": last_entry.get("session_id", trace_file.stem),
                "branch": branch,
            },
        }
    return None


def get_workspace_context(
    *,
    workspace: str = "",
    data_dir: Path | None = None,
    memory_limit: int = 3,
    exclude_session_id: str | None = None,
    current_branch: str | None = None,
) -> dict[str, Any]:
    """Retrieve the latest cross-agent handoff, recent memories, and branch-aware digest."""
    resolved_dir = data_dir or get_data_dir()
    db_path = get_db_path(resolved_dir)
    target_norm = normalize_workspace(workspace)
    resolved_branch = current_branch if current_branch is not None else get_git_branch(workspace)

    handoff: dict[str, Any] | None = None
    memories: list[dict[str, Any]] = []

    if db_path.exists():
        svc = CrossMemoryService(data_dir=resolved_dir)
        try:
            try:
                handoff_candidates = svc.search(
                    query=f"Handoff {workspace}".strip() or "Handoff",
                    cluster_label="handoffs",
                    limit=20,
                )
                matched_handoffs = [
                    item
                    for item in handoff_candidates
                    if _workspace_matches(str(item.get("workspace", "")), target_norm)
                    and (
                        not exclude_session_id
                        or (item.get("payload_kv") or {}).get("session_id") != exclude_session_id
                    )
                ]
                matched_handoffs.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
                if matched_handoffs:
                    handoff = matched_handoffs[0]

                mem_candidates = svc.search(
                    query=f"{workspace} memory context".strip() or "memory context",
                    cluster_label=None,
                    limit=25,
                )
                matched_memories = [
                    item
                    for item in mem_candidates
                    if item.get("cluster_label") != "handoffs"
                    and _workspace_matches(str(item.get("workspace", "")), target_norm)
                ]
                matched_memories.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
                memories = matched_memories[:memory_limit]
            except Exception:
                # Degrade gracefully if embeddings/search fail (e.g., offline model cache miss).
                pass
        finally:
            svc.close()

    if handoff is None:
        handoff = _read_latest_trace_handoff(
            resolved_dir / "traces",
            target_norm,
            exclude_session_id=exclude_session_id,
        )

    prev_branch = _extract_handoff_branch(handoff) if handoff else ""
    branch_changed = bool(prev_branch and resolved_branch and prev_branch != resolved_branch)
    source_agent = (
        str(handoff.get("agent") or handoff.get("agente") or "unknown")
        if handoff
        else ""
    )

    lines: list[str] = []
    if handoff or memories:
        header = f"[cross-memory] workspace={workspace or 'default'}"
        if resolved_branch:
            header += f" branch={resolved_branch}"
        lines.append(header)

        if branch_changed:
            lines.append(f"Branch alterada: {prev_branch} -> {resolved_branch}")

        if handoff:
            created_at = handoff.get("created_at") or ""
            summary = _extract_handoff_summary(handoff)
            branch_note = f", branch={prev_branch}" if prev_branch else ""
            lines.append(f"Ultimo handoff ({source_agent}{branch_note} @ {created_at}): {summary}")

        if memories:
            lines.append(f"Memorias ({len(memories)}):")
            for mem in memories:
                cluster = mem.get("cluster_label", "general")
                mem_agent = str(mem.get("agent") or mem.get("agente") or "")
                agent_tag = f"({mem_agent}) " if mem_agent else ""
                snippet = " ".join(str(mem.get("vector_text", "")).split())[:120]
                lines.append(f"- [{cluster}] {agent_tag}{snippet}")

    return {
        "workspace": workspace,
        "branch": resolved_branch,
        "previous_branch": prev_branch,
        "branch_changed": branch_changed,
        "source_agent": source_agent,
        "handoff": handoff,
        "memories": memories,
        "digest": "\n".join(lines),
    }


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
    branch: str | None = None,
    payload: dict[str, Any] | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Append an origin-to-end trace event and auto-compact on session_end."""
    traces_dir = get_traces_dir(data_dir)
    trace_file = traces_dir / f"{session_id}.jsonl"
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    if branch is not None:
        resolved_branch = branch
    elif payload and payload.get("branch"):
        resolved_branch = str(payload["branch"]).strip()
    else:
        resolved_branch = get_git_branch(workspace)

    entry = {
        "ts": ts,
        "event": event_type,
        "agente": agente,
        "session_id": session_id,
        "workspace": workspace,
        "branch": resolved_branch,
        "payload": payload or {},
    }
    with trace_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    result: dict[str, Any] = {
        "trace_file": str(trace_file),
        "event": event_type,
        "branch": resolved_branch,
    }

    if event_type == "session_start":
        ctx = get_workspace_context(
            workspace=workspace,
            data_dir=data_dir,
            exclude_session_id=session_id,
            current_branch=resolved_branch,
        )
        result["digest"] = ctx["digest"]
        if ctx["handoff"]:
            result["handoff"] = ctx["handoff"]
        if ctx["memories"]:
            result["memories_count"] = len(ctx["memories"])
        if ctx.get("branch_changed"):
            result["branch_changed"] = True
            result["previous_branch"] = ctx.get("previous_branch", "")

    if event_type in ("session_end", "handoff"):
        lines = trace_file.read_text(encoding="utf-8", errors="replace").splitlines()
        readable_lines: list[str] = []
        for raw_line in lines:
            if not raw_line.strip():
                continue
            try:
                ev = json.loads(raw_line)
                ev_payload = ev.get("payload") or {}
                ev_branch = ev.get("branch") or resolved_branch
                branch_part = f" branch={ev_branch}" if ev_branch else ""
                readable_lines.append(
                    f"{ev.get('event', '')} ({ev.get('agente', '')}{branch_part}): "
                    f"{json.dumps(ev_payload, ensure_ascii=False)}"
                )
            except json.JSONDecodeError:
                readable_lines.append(raw_line)
        raw_trace = "\n".join(readable_lines)
        compacted = optimize_context(
            text=raw_trace,
            query=f"{agente} {workspace} {resolved_branch}".strip(),
            max_tokens=600,
        )
        branch_suffix = f" branch={resolved_branch}" if resolved_branch else ""
        svc = CrossMemoryService(data_dir=data_dir)
        try:
            saved = svc.capture(
                agente=agente,
                cluster_label="handoffs",
                vector_text=f"Handoff sessao {session_id} ({agente}{branch_suffix}): {compacted['optimized_text'][:200]}",
                payload_kv={
                    "session_id": session_id,
                    "trace_file": str(trace_file),
                    "events_count": len(lines),
                    "branch": resolved_branch,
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
    parser.add_argument("--branch", default=None, help="Optional git branch override")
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
        branch=args.branch,
        payload=payload,
        data_dir=args.data_dir,
    )
    if args.event == "session_start" and res.get("digest"):
        print(res["digest"])
    else:
        print(json.dumps(res, ensure_ascii=False))
