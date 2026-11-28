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


if __name__ == "__main__":
    test_capture_and_search()
    print("ALL TESTS PASSED")
