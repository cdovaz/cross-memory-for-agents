"""Markdown writer with required `agente` frontmatter."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip().lower()).strip("-")
    return slug[:max_len] or "memory"


def write_memory_markdown(
    memories_dir: Path,
    *,
    memory_id: str,
    agente: str,
    cluster_label: str,
    vector_text: str,
    payload_kv: dict[str, Any],
    workspace: str = "",
    created_at: str | None = None,
) -> Path:
    """Write a memory entry as a Markdown file with `agente` in its YAML header."""
    ts = created_at or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    cluster_dir = memories_dir / _slugify(cluster_label)
    cluster_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{_slugify(vector_text, 40)}_{memory_id[:8]}.md"
    md_path = cluster_dir / filename

    kv_lines = "\n".join(f"- **{k}**: `{v}`" for k, v in payload_kv.items()) if payload_kv else "_Nenhum valor-chave adicional_"
    content = (
        f"---\n"
        f"id: {memory_id}\n"
        f"agente: {agente}\n"
        f"cluster: {cluster_label}\n"
        f"workspace: {workspace}\n"
        f"created_at: {ts}\n"
        f"---\n\n"
        f"# {vector_text}\n\n"
        f"## Dados (Chave-Valor)\n"
        f"{kv_lines}\n\n"
        f"```json\n"
        f"{json.dumps(payload_kv, ensure_ascii=False, indent=2)}\n"
        f"```\n"
    )
    md_path.write_text(content, encoding="utf-8")
    return md_path
