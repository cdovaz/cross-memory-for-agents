"""Smoke test for cross-memory dual-write and labeled cluster search."""

import tempfile
from pathlib import Path

from cross_memory.service import CrossMemoryService


def test_capture_and_search() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        svc = CrossMemoryService(data_dir=Path(tmp))
        try:
            saved = svc.capture(
                agente="antigravity-cli",
                cluster_label="links de internet",
                vector_text="GitHub - repositório principal do projeto cross-memory",
                payload_kv={"url": "https://github.com/daniel/cross-memory"},
                workspace="C:\\projetosdaniel\\cross-memory",
            )

            md_content = Path(saved["md_path"]).read_text(encoding="utf-8")
            assert "agente: antigravity-cli" in md_content
            assert "cluster: links de internet" in md_content
            assert "https://github.com/daniel/cross-memory" in md_content

            clusters = svc.clusters()
            assert len(clusters) == 1
            assert clusters[0]["label"] == "links de internet"
            assert clusters[0]["count"] == 1

            results = svc.search(query="repositório github cross-memory", cluster_label="links de internet")
            assert len(results) == 1
            assert results[0]["payload_kv"]["url"] == "https://github.com/daniel/cross-memory"
            assert results[0]["agent"] == "antigravity-cli"
        finally:
            svc.close()


def test_search_conversations() -> None:
    import json

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        history_path = root / "history.jsonl"
        history_path.write_text(
            json.dumps(
                {
                    "display": "vamos testar o artur-vb hoje",
                    "timestamp": 1791909723602,
                    "workspace": "C:\\projetosdaniel",
                    "conversationId": "conv-123",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        brain_dir = root / "brain"
        conv_dir = brain_dir / "conv-456"
        conv_dir.mkdir(parents=True)
        (conv_dir / "notes.md").write_text("Pesquisa do professor-to-study sobre neurociencia", encoding="utf-8")

        svc = CrossMemoryService(data_dir=root / "data")
        try:
            res_artur = svc.search_conversations(query="artur-vb", history_path=history_path, brain_dir=brain_dir)
            assert len(res_artur) == 1
            assert res_artur[0]["source"] == "user_prompt"
            assert res_artur[0]["conversation_id"] == "conv-123"

            res_prof = svc.search_conversations(query="professor-to-study", history_path=history_path, brain_dir=brain_dir)
            assert len(res_prof) == 1
            assert res_prof[0]["source"] == "agent_artifact"
            assert res_prof[0]["conversation_id"] == "conv-456"
        finally:
            svc.close()


def test_context_optimization() -> None:
    svc = CrossMemoryService(data_dir=Path(tempfile.mkdtemp()))
    try:
        lines = [f"conversa generica numero {i} sem relevancia" for i in range(60)]
        lines.insert(10, "decisao: usar C:/projetosdaniel/cross-memory com `uv run cross-memory-mcp`")
        lines.insert(45, "error: bug corrigido no commit 1bce18d")
        big_text = "\n".join(lines)

        res = svc.optimize_context(text=big_text, query="cross-memory commit", max_tokens=120)
        assert res["optimized_tokens"] <= 120
        assert res["compression_ratio"] < 1.0
        assert "cross-memory" in res["optimized_text"]
        assert "1bce18d" in res["optimized_text"]
    finally:
        svc.close()


def test_hooks_origin_to_end() -> None:
    from cross_memory.hooks import install_claude_hooks, record_hook_event

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        r1 = record_hook_event(
            event_type="session_start",
            agente="claude-code",
            session_id="sess-001",
            workspace="C:\\projetosdaniel\\cross-memory",
            data_dir=root,
        )
        assert Path(r1["trace_file"]).exists()

        record_hook_event(
            event_type="prompt",
            agente="claude-code",
            session_id="sess-001",
            workspace="C:\\projetosdaniel\\cross-memory",
            payload={"prompt": "implementar hooks"},
            data_dir=root,
        )
        r3 = record_hook_event(
            event_type="session_end",
            agente="claude-code",
            session_id="sess-001",
            workspace="C:\\projetosdaniel\\cross-memory",
            data_dir=root,
        )
        assert "handoff_memory_id" in r3

        settings = install_claude_hooks(settings_path=root / ".claude" / "settings.json")
        assert settings.exists()
        assert "cross-memory-hook" in settings.read_text(encoding="utf-8")


def test_observability_actions() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        svc = CrossMemoryService(data_dir=Path(tmp))
        try:
            res = svc.log_action(
                agente="code-worker",
                action_type="command",
                name="run_command",
                args={"cmd": "python tests/test_core.py"},
                result_summary="ALL TESTS PASSED",
                status="ok",
                session_id="sess-obs-1",
            )
            assert res["logged"] is True

            svc.log_action(
                agente="violeta",
                action_type="function",
                name="memory_search",
                args={"query": "cross-memory"},
                status="ok",
            )

            worker_actions = svc.get_actions(agente="code-worker")
            assert len(worker_actions) == 1
            assert worker_actions[0]["name"] == "run_command"

            all_funcs = svc.get_actions(action_type="function")
            assert len(all_funcs) == 1
            assert all_funcs[0]["agente"] == "violeta"
        finally:
            svc.close()


if __name__ == "__main__":
    test_capture_and_search()
    test_search_conversations()
    test_context_optimization()
    test_hooks_origin_to_end()
    test_observability_actions()
    print("ALL TESTS PASSED")
