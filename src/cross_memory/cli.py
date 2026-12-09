"""Unified CLI for cross-memory setup, workspace init, agent launch, and status."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, Sequence

from cross_memory.config import get_data_dir, get_db_path, get_memories_dir
from cross_memory.embedder import embed_text
from cross_memory.hooks import get_workspace_context, install_claude_hooks
from cross_memory.service import CrossMemoryService

PROJECT_CONFIG_NAME = ".cross-memory.toml"

# Uniform agent command specification: binary name, prompt flag, and optional sub-agent profile.
AGENT_COMMAND_SPECS: dict[str, dict[str, str | None]] = {
    "claude": {"bin": "claude", "prompt_flag": None, "agent_flag": None, "default_agent": None},
    "claude-code": {"bin": "claude", "prompt_flag": None, "agent_flag": None, "default_agent": None},
    "antigravity": {"bin": "antigravity", "prompt_flag": None, "agent_flag": "--agent", "default_agent": None},
    "antigravity-cli": {"bin": "antigravity", "prompt_flag": None, "agent_flag": "--agent", "default_agent": None},
    "violeta": {"bin": "antigravity", "prompt_flag": None, "agent_flag": "--agent", "default_agent": "violeta"},
    "default": {"bin": "antigravity", "prompt_flag": None, "agent_flag": "--agent", "default_agent": "default"},
    "codex": {"bin": "codex", "prompt_flag": None, "agent_flag": None, "default_agent": None},
    "gemini": {"bin": "gemini", "prompt_flag": "-i", "agent_flag": None, "default_agent": None},
}


def find_project_config(start_dir: Path | None = None) -> Path | None:
    """Walk up from start_dir to locate the nearest .cross-memory.toml file."""
    current = (start_dir or Path.cwd()).resolve()
    for directory in (current, *current.parents):
        candidate = directory / PROJECT_CONFIG_NAME
        if candidate.is_file():
            return candidate
    return None


def load_project_config(start_dir: Path | None = None) -> dict[str, Any]:
    """Load .cross-memory.toml using stdlib tomllib; return {} if missing or invalid."""
    cfg_path = find_project_config(start_dir)
    if cfg_path is None:
        return {}
    try:
        with cfg_path.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    data["config_path"] = str(cfg_path)
    return data


def write_project_config(
    target_dir: Path,
    *,
    project: str | None = None,
    workspace: str | None = None,
) -> tuple[Path, dict[str, str]]:
    """Write formatted .cross-memory.toml without external TOML writer dependencies."""
    resolved_dir = target_dir.resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    ws_value = workspace or str(resolved_dir)
    proj_value = project or resolved_dir.name
    content = (
        "# Cross-Memory workspace configuration\n"
        f"workspace = {json.dumps(ws_value, ensure_ascii=False)}\n"
        f"project = {json.dumps(proj_value, ensure_ascii=False)}\n"
    )
    cfg_path = resolved_dir / PROJECT_CONFIG_NAME
    cfg_path.write_text(content, encoding="utf-8")
    return cfg_path, {"workspace": ws_value, "project": proj_value}


def _resolve_workspace(explicit: str | None) -> tuple[str, dict[str, Any]]:
    cfg = load_project_config(Path.cwd())
    if explicit:
        return explicit, cfg
    if cfg.get("workspace"):
        return str(cfg["workspace"]), cfg
    return str(Path.cwd().resolve()), cfg


def _read_json_dict(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read a JSON object from path; return (None, error) if invalid JSON."""
    if not path.exists():
        return {}, None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, str(exc)
    if not isinstance(loaded, dict):
        return None, "Expected top-level JSON object"
    return loaded, None


def _upsert_mcp_server(
    config_path: Path,
    *,
    server_name: str = "cross-memory",
    server_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Register cross-memory in an agent MCP JSON config without overwriting other servers."""
    data, err = _read_json_dict(config_path)
    if data is None:
        return {"path": str(config_path), "status": "skipped_invalid_json", "error": err}

    mcp_servers = data.get("mcpServers")
    if mcp_servers is None:
        mcp_servers = {}
        data["mcpServers"] = mcp_servers
    elif not isinstance(mcp_servers, dict):
        return {
            "path": str(config_path),
            "status": "skipped_invalid_structure",
            "error": "mcpServers is not a JSON object",
        }

    if server_name in mcp_servers:
        return {"path": str(config_path), "status": "already_configured"}

    mcp_servers[server_name] = server_cfg or {"command": "cross-memory-mcp", "args": []}
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"path": str(config_path), "status": "configured"}


def _detect_integration_targets(home_dir: Path) -> dict[str, dict[str, Any]]:
    """Inspect known agent config locations under home_dir without modifying them."""
    claude_dir = home_dir / ".claude"
    claude_settings = claude_dir / "settings.json"
    claude_mcp = home_dir / ".claude.json"
    gemini_dir = home_dir / ".gemini"
    gemini_settings = gemini_dir / "settings.json"
    antigravity_dir = gemini_dir / "antigravity"
    antigravity_mcp = antigravity_dir / "mcp_config.json"
    antigravity_cli_dir = gemini_dir / "antigravity-cli"
    antigravity_cli_settings = antigravity_cli_dir / "settings.json"
    antigravity_cli_mcp = antigravity_cli_dir / "mcp_config.json"
    antigravity_cli_target = (
        antigravity_cli_settings
        if antigravity_cli_settings.exists() and not antigravity_cli_mcp.exists()
        else antigravity_cli_mcp
    )
    cursor_dir = home_dir / ".cursor"
    cursor_mcp = cursor_dir / "mcp.json"

    def _has_mcp(path: Path) -> bool:
        data, _ = _read_json_dict(path)
        if not data:
            return False
        servers = data.get("mcpServers")
        return isinstance(servers, dict) and "cross-memory" in servers

    def _has_claude_hook(path: Path) -> bool:
        data, _ = _read_json_dict(path)
        if not data:
            return False
        hooks = data.get("hooks")
        if not isinstance(hooks, dict):
            return False
        entries = hooks.get("SessionStart")
        return isinstance(entries, list) and any(
            isinstance(e, dict) and "cross-memory-hook" in str(e.get("command", ""))
            for e in entries
        )

    return {
        "claude_hooks": {
            "detected": claude_dir.exists() or claude_settings.exists(),
            "configured": _has_claude_hook(claude_settings),
            "path": str(claude_settings),
        },
        "claude_mcp": {
            "detected": claude_mcp.exists(),
            "configured": _has_mcp(claude_mcp),
            "path": str(claude_mcp),
        },
        "gemini_mcp": {
            "detected": gemini_dir.exists() or gemini_settings.exists(),
            "configured": _has_mcp(gemini_settings),
            "path": str(gemini_settings),
        },
        "antigravity_mcp": {
            "detected": antigravity_dir.exists() or antigravity_mcp.exists(),
            "configured": _has_mcp(antigravity_mcp),
            "path": str(antigravity_mcp),
        },
        "antigravity_cli_mcp": {
            "detected": (
                antigravity_cli_dir.exists()
                or antigravity_cli_settings.exists()
                or antigravity_cli_mcp.exists()
            ),
            "configured": _has_mcp(antigravity_cli_target),
            "path": str(antigravity_cli_target),
        },
        "cursor_mcp": {
            "detected": cursor_dir.exists() or cursor_mcp.exists(),
            "configured": _has_mcp(cursor_mcp),
            "path": str(cursor_mcp),
        },
    }


def run_setup(
    *,
    data_dir: Path | None = None,
    home_dir: Path | None = None,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    """Initialize data_dir/DB, warm up embedder, and register hooks/MCP in detected agents."""
    resolved_data = (data_dir or get_data_dir()).expanduser().resolve()
    resolved_data.mkdir(parents=True, exist_ok=True)
    get_memories_dir(resolved_data).mkdir(parents=True, exist_ok=True)
    (resolved_data / "traces").mkdir(parents=True, exist_ok=True)

    svc = CrossMemoryService(data_dir=resolved_data)
    svc.close()

    if skip_warmup:
        warmup: dict[str, Any] = {"status": "skipped"}
    else:
        try:
            embed_text("cross-memory warmup")
            warmup = {"status": "ok"}
        except Exception as exc:
            warmup = {"status": "failed", "error": str(exc)}

    resolved_home = (home_dir or Path.home()).expanduser().resolve()
    targets = _detect_integration_targets(resolved_home)
    integrations: dict[str, Any] = {}

    claude_hook_info = targets["claude_hooks"]
    if claude_hook_info["detected"]:
        settings_path = Path(claude_hook_info["path"])
        data, err = _read_json_dict(settings_path)
        if data is None:
            integrations["claude_hooks"] = {
                "path": str(settings_path),
                "status": "skipped_invalid_json",
                "error": err,
            }
        else:
            installed_path = install_claude_hooks(settings_path=settings_path)
            integrations["claude_hooks"] = {"path": str(installed_path), "status": "configured"}

    for key in ("claude_mcp", "gemini_mcp", "antigravity_mcp", "antigravity_cli_mcp", "cursor_mcp"):
        info = targets[key]
        if info["detected"]:
            integrations[key] = _upsert_mcp_server(Path(info["path"]))

    return {
        "data_dir": str(resolved_data),
        "warmup": warmup,
        "integrations": integrations,
    }


def _build_agent_command(
    agente: str,
    *,
    agent_profile: str | None = None,
    prompt: str = "",
    extra_args: Sequence[str] = (),
) -> tuple[list[str], str | None]:
    spec = AGENT_COMMAND_SPECS.get(agente.lower(), {"bin": agente, "prompt_flag": None})
    cmd: list[str] = [str(spec["bin"])]
    resolved_profile = agent_profile or spec.get("default_agent")
    if resolved_profile:
        agent_flag = spec.get("agent_flag") or "--agent"
        cmd.extend([str(agent_flag), str(resolved_profile)])
    if prompt:
        flag = spec.get("prompt_flag")
        if flag:
            cmd.extend([str(flag), prompt])
        else:
            cmd.append(prompt)
    cmd.extend(extra_args)
    return cmd, str(resolved_profile) if resolved_profile else None


def _execute_agent_launch(
    *,
    agente: str,
    workspace: str,
    data_dir: Path | None = None,
    agent_profile: str | None = None,
    prompt: str = "",
    extra_args: Sequence[str] = (),
    dry_run: bool = False,
) -> int:
    ctx = get_workspace_context(workspace=workspace, data_dir=data_dir)
    digest = str(ctx.get("digest") or "")
    combined_parts = [part for part in (digest, prompt.strip()) if part]
    combined_prompt = "\n\n".join(combined_parts)
    cmd, resolved_profile = _build_agent_command(
        agente,
        agent_profile=agent_profile,
        prompt=combined_prompt,
        extra_args=extra_args,
    )

    summary = {
        "dry_run": dry_run,
        "agente": agente,
        "agent_profile": resolved_profile,
        "workspace": workspace,
        "branch": ctx.get("branch", ""),
        "previous_branch": ctx.get("previous_branch", ""),
        "branch_changed": bool(ctx.get("branch_changed", False)),
        "source_agent": ctx.get("source_agent", ""),
        "handoff_found": ctx.get("handoff") is not None,
        "memories_count": len(ctx.get("memories") or []),
        "digest": digest,
        "command": cmd,
    }

    if dry_run:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    executable = shutil.which(cmd[0])
    if executable is None and cmd[0] == "antigravity":
        executable = shutil.which("antigravity-cli")
    if executable is None:
        print(
            json.dumps(
                {"error": f"Executable not found on PATH: {cmd[0]}", "command": cmd},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1

    launch_cwd = Path(workspace) if Path(workspace).is_dir() else Path.cwd()
    proc = subprocess.run([executable, *cmd[1:]], cwd=launch_cwd, check=False)
    return proc.returncode


def gather_status(
    *,
    data_dir: Path | None = None,
    home_dir: Path | None = None,
    workspace: str | None = None,
) -> dict[str, Any]:
    """Collect data_dir stats, memory/cluster counts, traces, and detected integrations."""
    resolved_data = (data_dir or get_data_dir()).expanduser().resolve()
    db_path = get_db_path(resolved_data)
    resolved_ws, proj_cfg = _resolve_workspace(workspace)

    clusters: list[dict[str, Any]] = []
    memories_total = 0
    if db_path.exists():
        svc = CrossMemoryService(data_dir=resolved_data)
        try:
            raw_clusters = svc.clusters()
            clusters = [
                {"label": c.get("label", ""), "count": int(c.get("count", 0))}
                for c in raw_clusters
            ]
            memories_total = sum(c["count"] for c in clusters)
        finally:
            svc.close()

    traces_dir = resolved_data / "traces"
    trace_files = (
        sorted(traces_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        if traces_dir.exists()
        else []
    )

    resolved_home = (home_dir or Path.home()).expanduser().resolve()
    return {
        "data_dir": str(resolved_data),
        "db_exists": db_path.exists(),
        "workspace": resolved_ws,
        "project": proj_cfg.get("project"),
        "project_config": proj_cfg.get("config_path"),
        "memories_total": memories_total,
        "clusters": clusters,
        "traces": {
            "count": len(trace_files),
            "latest": trace_files[0].name if trace_files else None,
        },
        "integrations": _detect_integration_targets(resolved_home),
    }


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser and subcommands."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=None, help="Override cross-memory data directory")

    parser = argparse.ArgumentParser(
        prog="cross-memory",
        description="Cross-conversation memory CLI for setup, workspace init, agent launch, and status",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # setup
    setup_p = subparsers.add_parser("setup", parents=[common], help="Initialize data_dir, warm up embedder, and register integrations")
    setup_p.add_argument("--home-dir", type=Path, default=None, help="Override home directory for agent config detection")
    setup_p.add_argument("--skip-warmup", action="store_true", help="Skip fastembed model warm-up")

    # project <subcommand>
    project_p = subparsers.add_parser("project", help="Manage workspace .cross-memory.toml configuration")
    project_sub = project_p.add_subparsers(dest="project_command", required=True)
    init_p = project_sub.add_parser("init", help="Create .cross-memory.toml in the workspace root")
    init_p.add_argument("path", nargs="?", type=Path, default=None, help="Workspace directory (defaults to CWD)")
    init_p.add_argument("--project", "-p", default=None, help="Project name")
    init_p.add_argument("--workspace", "-w", default=None, help="Workspace identifier/path")
    init_p.add_argument("--force", action="store_true", help="Overwrite existing .cross-memory.toml")

    # run <agente>
    run_p = subparsers.add_parser("run", parents=[common], help="Launch an agent preloaded with latest workspace handoff")
    run_p.add_argument("agente", help="Agent name or executable (e.g. claude, antigravity, violeta, default, gemini, codex)")
    run_p.add_argument("--agent", dest="agent_profile", default=None, help="Optional sub-agent profile (e.g. violeta, default)")
    run_p.add_argument("--workspace", "-w", default=None, help="Workspace override")
    run_p.add_argument("--prompt", default="", help="Additional initial prompt")
    run_p.add_argument("--dry-run", action="store_true", help="Print resolved command and digest without launching")
    run_p.add_argument("extra_args", nargs="*", help="Extra arguments forwarded to the agent")

    # continue
    cont_p = subparsers.add_parser("continue", parents=[common], help="Resume the last workspace handoff with its agent")
    cont_p.add_argument("--agente", default=None, help="Override agent to launch")
    cont_p.add_argument("--agent", dest="agent_profile", default=None, help="Optional sub-agent profile (e.g. violeta, default)")
    cont_p.add_argument("--workspace", "-w", default=None, help="Workspace override")
    cont_p.add_argument("--prompt", default="", help="Additional prompt")
    cont_p.add_argument("--dry-run", action="store_true", help="Print resolved command and digest without launching")

    # status
    status_p = subparsers.add_parser("status", parents=[common], help="Display cross-memory storage, memory counts, and integrations")
    status_p.add_argument("--home-dir", type=Path, default=None, help="Override home directory for agent config detection")
    status_p.add_argument("--workspace", "-w", default=None, help="Workspace override")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `cross-memory`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "setup":
        res = run_setup(
            data_dir=args.data_dir,
            home_dir=args.home_dir,
            skip_warmup=args.skip_warmup,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "project" and args.project_command == "init":
        target_dir = (args.path or Path.cwd()).resolve()
        existing_path = target_dir / PROJECT_CONFIG_NAME
        if existing_path.exists() and not args.force:
            existing = load_project_config(target_dir)
            print(
                json.dumps(
                    {
                        "status": "exists",
                        "config_path": str(existing_path),
                        "workspace": existing.get("workspace"),
                        "project": existing.get("project"),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        cfg_path, values = write_project_config(
            target_dir,
            project=args.project,
            workspace=args.workspace,
        )
        print(
            json.dumps(
                {
                    "status": "created",
                    "config_path": str(cfg_path),
                    **values,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "run":
        workspace, _ = _resolve_workspace(args.workspace)
        return _execute_agent_launch(
            agente=args.agente,
            workspace=workspace,
            data_dir=args.data_dir,
            agent_profile=args.agent_profile,
            prompt=args.prompt,
            extra_args=args.extra_args,
            dry_run=args.dry_run,
        )

    if args.command == "continue":
        workspace, _ = _resolve_workspace(args.workspace)
        agente = args.agente
        if not agente:
            ctx = get_workspace_context(workspace=workspace, data_dir=args.data_dir)
            handoff = ctx.get("handoff") or {}
            agente = str(handoff.get("agent") or "claude")
        return _execute_agent_launch(
            agente=agente,
            workspace=workspace,
            data_dir=args.data_dir,
            agent_profile=args.agent_profile,
            prompt=args.prompt,
            dry_run=args.dry_run,
        )

    if args.command == "status":
        res = gather_status(
            data_dir=args.data_dir,
            home_dir=args.home_dir,
            workspace=args.workspace,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
