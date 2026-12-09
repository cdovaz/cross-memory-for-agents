"""Isolated unit tests for cross_memory.cli and session_start digest in hooks."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from cross_memory import cli, hooks
from cross_memory.config import get_db_path
from cross_memory.service import CrossMemoryService

FAKE_VEC = [0.1] * 384


class TestCrossMemoryCLI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / "data"
        self.home_dir = self.root / "home"
        self.workspace_dir = self.root / "workspace"
        self.home_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_cli(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(argv)
        return code, buf.getvalue()

    def test_setup_preserves_existing_configs_and_skips_warmup(self) -> None:
        claude_dir = self.home_dir / ".claude"
        claude_dir.mkdir(parents=True)
        claude_settings = claude_dir / "settings.json"
        claude_settings.write_text(
            json.dumps({"hooks": {"PreToolUse": [{"type": "command", "command": "keep-me"}]}}),
            encoding="utf-8",
        )

        claude_mcp = self.home_dir / ".claude.json"
        claude_mcp.write_text(
            json.dumps({"mcpServers": {"other-mcp": {"command": "other", "args": []}}}),
            encoding="utf-8",
        )

        gemini_dir = self.home_dir / ".gemini"
        gemini_dir.mkdir(parents=True)
        gemini_settings = gemini_dir / "settings.json"
        gemini_settings.write_text(
            json.dumps({"theme": "dark", "mcpServers": {"existing-gemini": {"command": "gx"}}}),
            encoding="utf-8",
        )

        cursor_dir = self.home_dir / ".cursor"
        cursor_dir.mkdir(parents=True)
        cursor_mcp = cursor_dir / "mcp.json"
        cursor_mcp.write_text(
            json.dumps({"mcpServers": {"existing-cursor": {"command": "cx"}}}),
            encoding="utf-8",
        )

        code, out = self._run_cli(
            [
                "setup",
                "--data-dir",
                str(self.data_dir),
                "--home-dir",
                str(self.home_dir),
                "--skip-warmup",
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["warmup"]["status"], "skipped")
        self.assertTrue(get_db_path(self.data_dir).exists())
        self.assertTrue((self.data_dir / "memories").is_dir())
        self.assertTrue((self.data_dir / "traces").is_dir())

        updated_claude = json.loads(claude_settings.read_text(encoding="utf-8"))
        self.assertIn("PreToolUse", updated_claude["hooks"])
        self.assertIn("SessionStart", updated_claude["hooks"])

        for mcp_file, existing_key in (
            (claude_mcp, "other-mcp"),
            (gemini_settings, "existing-gemini"),
            (cursor_mcp, "existing-cursor"),
        ):
            parsed = json.loads(mcp_file.read_text(encoding="utf-8"))
            self.assertIn(existing_key, parsed["mcpServers"])
            self.assertIn("cross-memory", parsed["mcpServers"])

    def test_setup_handles_offline_warmup_error_gracefully(self) -> None:
        with mock.patch("cross_memory.cli.embed_text", side_effect=RuntimeError("offline")):
            code, out = self._run_cli(
                [
                    "setup",
                    "--data-dir",
                    str(self.data_dir),
                    "--home-dir",
                    str(self.home_dir),
                ]
            )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["warmup"]["status"], "failed")
        self.assertIn("offline", payload["warmup"]["error"])

    def test_project_init_and_nested_toml_discovery(self) -> None:
        code, out = self._run_cli(
            [
                "project",
                "init",
                str(self.workspace_dir),
                "--project",
                "demo-proj",
            ]
        )
        self.assertEqual(code, 0)
        res = json.loads(out)
        self.assertEqual(res["status"], "created")

        toml_path = self.workspace_dir / ".cross-memory.toml"
        self.assertTrue(toml_path.is_file())
        with toml_path.open("rb") as f:
            parsed = tomllib.load(f)
        self.assertEqual(parsed["project"], "demo-proj")
        self.assertEqual(parsed["workspace"], str(self.workspace_dir.resolve()))

        nested = self.workspace_dir / "src" / "pkg"
        nested.mkdir(parents=True)
        loaded = cli.load_project_config(nested)
        self.assertEqual(loaded["project"], "demo-proj")

        # Idempotent without --force
        code2, out2 = self._run_cli(["project", "init", str(self.workspace_dir), "--project", "other"])
        self.assertEqual(code2, 0)
        self.assertEqual(json.loads(out2)["status"], "exists")

        # Overwrites with --force
        code3, out3 = self._run_cli(
            ["project", "init", str(self.workspace_dir), "--project", "other", "--force"]
        )
        self.assertEqual(code3, 0)
        self.assertEqual(json.loads(out3)["project"], "other")

    def test_session_start_prints_compact_digest_and_run_continue_dry_run(self) -> None:
        ws = str(self.workspace_dir.resolve())
        self._run_cli(["project", "init", ws, "--project", "demo-proj"])

        with mock.patch("cross_memory.service.embed_text", return_value=FAKE_VEC):
            svc = CrossMemoryService(data_dir=self.data_dir)
            try:
                svc.capture(
                    agente="codex",
                    cluster_label="decisions",
                    vector_text="Use SQLite WAL mode for concurrent hook writes",
                    workspace=ws,
                )
            finally:
                svc.close()

            hooks.record_hook_event(
                event_type="prompt",
                agente="gemini",
                session_id="sess-42",
                workspace=ws,
                payload={"prompt": "Implement CLI setup and status"},
                data_dir=self.data_dir,
            )
            hooks.record_hook_event(
                event_type="session_end",
                agente="gemini",
                session_id="sess-42",
                workspace=ws,
                payload={"summary": "Finished draft"},
                data_dir=self.data_dir,
            )

            # Verify hooks.main() prints compact digest on session_start
            buf = io.StringIO()
            old_argv = sys.argv
            try:
                sys.argv = [
                    "cross-memory-hook",
                    "--event",
                    "session_start",
                    "--agente",
                    "claude-code",
                    "--workspace",
                    ws,
                    "--data-dir",
                    str(self.data_dir),
                ]
                with (
                    mock.patch("sys.stdin.isatty", return_value=True),
                    contextlib.redirect_stdout(buf),
                ):
                    hooks.main()
            finally:
                sys.argv = old_argv

            digest_out = buf.getvalue()
            self.assertIn("[cross-memory]", digest_out)
            self.assertIn("Ultimo handoff (gemini", digest_out)
            self.assertIn("Use SQLite WAL mode", digest_out)

            # Verify `run` and `continue` with --dry-run from workspace cwd
            old_cwd = Path.cwd()
            try:
                os.chdir(self.workspace_dir)
                run_code, run_out = self._run_cli(
                    ["run", "gemini", "--data-dir", str(self.data_dir), "--dry-run"]
                )
                self.assertEqual(run_code, 0)
                run_data = json.loads(run_out)
                self.assertTrue(run_data["dry_run"])
                self.assertTrue(run_data["handoff_found"])
                self.assertEqual(run_data["command"][0], "gemini")
                self.assertEqual(run_data["command"][1], "-i")
                self.assertIn("Ultimo handoff", run_data["command"][2])

                cont_code, cont_out = self._run_cli(
                    ["continue", "--data-dir", str(self.data_dir), "--dry-run"]
                )
                self.assertEqual(cont_code, 0)
                cont_data = json.loads(cont_out)
                self.assertEqual(cont_data["agente"], "gemini")
                self.assertTrue(cont_data["handoff_found"])
            finally:
                os.chdir(old_cwd)

    def test_status_reports_counts_traces_and_integrations(self) -> None:
        (self.home_dir / ".claude").mkdir(parents=True)
        self._run_cli(
            [
                "setup",
                "--data-dir",
                str(self.data_dir),
                "--home-dir",
                str(self.home_dir),
                "--skip-warmup",
            ]
        )
        self._run_cli(["project", "init", str(self.workspace_dir), "--project", "status-proj"])

        with mock.patch("cross_memory.service.embed_text", return_value=FAKE_VEC):
            svc = CrossMemoryService(data_dir=self.data_dir)
            try:
                svc.capture(
                    agente="claude",
                    cluster_label="notes",
                    vector_text="Architecture note",
                    workspace=str(self.workspace_dir),
                )
            finally:
                svc.close()

        hooks.record_hook_event(
            event_type="prompt",
            agente="claude",
            session_id="trace-1",
            workspace=str(self.workspace_dir),
            data_dir=self.data_dir,
        )

        old_cwd = Path.cwd()
        try:
            os.chdir(self.workspace_dir)
            code, out = self._run_cli(
                [
                    "status",
                    "--data-dir",
                    str(self.data_dir),
                    "--home-dir",
                    str(self.home_dir),
                ]
            )
        finally:
            os.chdir(old_cwd)

        self.assertEqual(code, 0)
        status_data = json.loads(out)
        self.assertEqual(status_data["data_dir"], str(self.data_dir.resolve()))
        self.assertTrue(status_data["db_exists"])
        self.assertEqual(status_data["project"], "status-proj")
        self.assertEqual(status_data["memories_total"], 1)
        self.assertEqual(status_data["traces"]["count"], 1)
        self.assertTrue(status_data["integrations"]["claude_hooks"]["configured"])

    def test_session_start_offline_fallback_uses_previous_trace(self) -> None:
        ws = str(self.workspace_dir.resolve())
        hooks.record_hook_event(
            event_type="prompt",
            agente="codex",
            session_id="prev-sess",
            workspace=ws,
            payload={"prompt": "Fix parser"},
            data_dir=self.data_dir,
        )
        with mock.patch("cross_memory.service.embed_text", side_effect=RuntimeError("offline")):
            res = hooks.record_hook_event(
                event_type="session_start",
                agente="claude-code",
                session_id="new-sess",
                workspace=ws,
                data_dir=self.data_dir,
            )
        self.assertIn("Ultimo handoff (codex", res["digest"])
        self.assertIn("Fix parser", res["digest"])

    def test_get_git_branch_and_fallbacks(self) -> None:
        self.assertEqual(hooks.get_git_branch(""), "")
        self.assertEqual(hooks.get_git_branch(str(self.root / "missing-dir")), "")

        ok_proc = mock.Mock(returncode=0, stdout="feat/auth\n")
        with mock.patch("cross_memory.hooks.subprocess.run", return_value=ok_proc) as run_mock:
            self.assertEqual(hooks.get_git_branch(str(self.workspace_dir)), "feat/auth")
            run_mock.assert_called_once()
            self.assertEqual(
                run_mock.call_args.args[0],
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            )

        err_proc = mock.Mock(returncode=128, stdout="")
        with mock.patch("cross_memory.hooks.subprocess.run", return_value=err_proc):
            self.assertEqual(hooks.get_git_branch(str(self.workspace_dir)), "")

        with mock.patch("cross_memory.hooks.subprocess.run", side_effect=FileNotFoundError("no git")):
            self.assertEqual(hooks.get_git_branch(str(self.workspace_dir)), "")

        with mock.patch(
            "cross_memory.hooks.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="git", timeout=2),
        ):
            self.assertEqual(hooks.get_git_branch(str(self.workspace_dir)), "")

    def test_setup_detects_antigravity_cli_without_overwriting_servers(self) -> None:
        claude_settings = self.home_dir / ".claude" / "settings.json"
        claude_settings.parent.mkdir(parents=True)
        claude_settings.write_text(
            json.dumps({"hooks": {"PreToolUse": [{"type": "command", "command": "keep-hook"}]}}),
            encoding="utf-8",
        )

        gemini_settings = self.home_dir / ".gemini" / "settings.json"
        gemini_settings.parent.mkdir(parents=True)
        gemini_settings.write_text(
            json.dumps({"mcpServers": {"existing-gemini": {"command": "gx"}}}),
            encoding="utf-8",
        )

        agy_cli_settings = self.home_dir / ".gemini" / "antigravity-cli" / "settings.json"
        agy_cli_settings.parent.mkdir(parents=True)
        agy_cli_settings.write_text(
            json.dumps({"theme": "violeta", "mcpServers": {"existing-agy-cli": {"command": "acx"}}}),
            encoding="utf-8",
        )

        code, out = self._run_cli(
            [
                "setup",
                "--data-dir",
                str(self.data_dir),
                "--home-dir",
                str(self.home_dir),
                "--skip-warmup",
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["integrations"]["claude_hooks"]["status"], "configured")
        self.assertEqual(payload["integrations"]["gemini_mcp"]["status"], "configured")
        self.assertEqual(payload["integrations"]["antigravity_cli_mcp"]["status"], "configured")

        agy_parsed = json.loads(agy_cli_settings.read_text(encoding="utf-8"))
        self.assertEqual(agy_parsed["theme"], "violeta")
        self.assertIn("existing-agy-cli", agy_parsed["mcpServers"])
        self.assertIn("cross-memory", agy_parsed["mcpServers"])

    def test_cross_agent_branch_switch_handoff_and_dry_run_agents(self) -> None:
        ws = str(self.workspace_dir.resolve())

        with mock.patch("cross_memory.service.embed_text", return_value=FAKE_VEC):
            with mock.patch("cross_memory.hooks.get_git_branch", return_value="feat/auth"):
                hooks.record_hook_event(
                    event_type="prompt",
                    agente="claude-code",
                    session_id="sess-claude-1",
                    workspace=ws,
                    payload={"prompt": "Implement JWT middleware"},
                    data_dir=self.data_dir,
                )
                end_res = hooks.record_hook_event(
                    event_type="session_end",
                    agente="claude-code",
                    session_id="sess-claude-1",
                    workspace=ws,
                    payload={"summary": "JWT middleware finished"},
                    data_dir=self.data_dir,
                )
            self.assertEqual(end_res["branch"], "feat/auth")

            trace_lines = [
                json.loads(line)
                for line in Path(end_res["trace_file"]).read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(all(item["branch"] == "feat/auth" for item in trace_lines))

            # Switch branch before launching Violeta in Antigravity CLI
            with mock.patch("cross_memory.hooks.get_git_branch", return_value="fix/login"):
                buf = io.StringIO()
                old_argv = sys.argv
                try:
                    sys.argv = [
                        "cross-memory-hook",
                        "--event",
                        "session_start",
                        "--agente",
                        "violeta",
                        "--session-id",
                        "sess-violeta-2",
                        "--workspace",
                        ws,
                        "--data-dir",
                        str(self.data_dir),
                    ]
                    with (
                        mock.patch("sys.stdin.isatty", return_value=True),
                        contextlib.redirect_stdout(buf),
                    ):
                        hooks.main()
                finally:
                    sys.argv = old_argv

                digest_out = buf.getvalue()
                self.assertIn("branch=fix/login", digest_out)
                self.assertIn("Branch alterada: feat/auth -> fix/login", digest_out)
                self.assertIn("Ultimo handoff (claude-code, branch=feat/auth", digest_out)
                self.assertIn("Implement JWT middleware", digest_out)

                # run antigravity --agent violeta --dry-run
                code_agy, out_agy = self._run_cli(
                    [
                        "run",
                        "antigravity",
                        "--agent",
                        "violeta",
                        "--workspace",
                        ws,
                        "--data-dir",
                        str(self.data_dir),
                        "--dry-run",
                    ]
                )
                self.assertEqual(code_agy, 0)
                agy_data = json.loads(out_agy)
                self.assertEqual(agy_data["command"][:3], ["antigravity", "--agent", "violeta"])
                self.assertTrue(agy_data["branch_changed"])
                self.assertEqual(agy_data["previous_branch"], "feat/auth")
                self.assertEqual(agy_data["branch"], "fix/login")
                self.assertEqual(agy_data["source_agent"], "claude-code")
                self.assertIn("Branch alterada: feat/auth -> fix/login", agy_data["command"][3])

                # run violeta --dry-run (shorthand profile)
                code_v, out_v = self._run_cli(
                    [
                        "run",
                        "violeta",
                        "--workspace",
                        ws,
                        "--data-dir",
                        str(self.data_dir),
                        "--dry-run",
                    ]
                )
                self.assertEqual(code_v, 0)
                self.assertEqual(json.loads(out_v)["command"][:3], ["antigravity", "--agent", "violeta"])

                # run antigravity-cli --agent default --dry-run
                code_def, out_def = self._run_cli(
                    [
                        "run",
                        "antigravity-cli",
                        "--agent",
                        "default",
                        "--workspace",
                        ws,
                        "--data-dir",
                        str(self.data_dir),
                        "--dry-run",
                    ]
                )
                self.assertEqual(code_def, 0)
                self.assertEqual(json.loads(out_def)["command"][:3], ["antigravity", "--agent", "default"])

                # run claude --dry-run
                code_claude, out_claude = self._run_cli(
                    [
                        "run",
                        "claude",
                        "--workspace",
                        ws,
                        "--data-dir",
                        str(self.data_dir),
                        "--dry-run",
                    ]
                )
                self.assertEqual(code_claude, 0)
                claude_data = json.loads(out_claude)
                self.assertEqual(claude_data["command"][0], "claude")
                self.assertIn("Ultimo handoff (claude-code", claude_data["command"][1])

                # continue resuming last handoff agent (claude-code -> claude) and overriding to violeta
                code_cont, out_cont = self._run_cli(
                    ["continue", "--workspace", ws, "--data-dir", str(self.data_dir), "--dry-run"]
                )
                self.assertEqual(code_cont, 0)
                cont_data = json.loads(out_cont)
                self.assertEqual(cont_data["agente"], "claude-code")
                self.assertEqual(cont_data["command"][0], "claude")

                code_cont_v, out_cont_v = self._run_cli(
                    [
                        "continue",
                        "--agente",
                        "antigravity",
                        "--agent",
                        "violeta",
                        "--workspace",
                        ws,
                        "--data-dir",
                        str(self.data_dir),
                        "--dry-run",
                    ]
                )
                self.assertEqual(code_cont_v, 0)
                self.assertEqual(json.loads(out_cont_v)["command"][:3], ["antigravity", "--agent", "violeta"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
