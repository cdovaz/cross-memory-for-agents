"""Search past conversation prompts (history.jsonl) and agent artifacts (brain/*.md)."""

import json
import re
from pathlib import Path
from typing import Any


def _default_antigravity_dir() -> Path:
    return Path.home() / ".gemini" / "antigravity-cli"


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
    history_path: Path | None = None,
    brain_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Search user prompts in history.jsonl and agent markdown artifacts in brain/."""
    query_clean = query.strip()
    if not query_clean:
        return []

    query_lower = query_clean.lower()
    tokens = [t for t in re.split(r"\s+", query_lower) if len(t) >= 2]
    base_dir = _default_antigravity_dir()
    hist_file = history_path or (base_dir / "history.jsonl")
    brain_root = brain_dir or (base_dir / "brain")

    results: list[dict[str, Any]] = []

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
                    display = entry.get("display", "")
                    if not isinstance(display, str) or not display:
                        continue
                    score = _score_text(display, query_lower, tokens)
                    if score > 0:
                        results.append(
                            {
                                "source": "user_prompt",
                                "conversation_id": entry.get("conversationId", ""),
                                "workspace": entry.get("workspace", ""),
                                "timestamp": entry.get("timestamp", 0),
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
            for md_file in conv_dir.glob("*.md"):
                try:
                    content = md_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                score = _score_text(content, query_lower, tokens)
                if score > 0:
                    results.append(
                        {
                            "source": "agent_artifact",
                            "conversation_id": conv_dir.name,
                            "file": str(md_file),
                            "timestamp": int(md_file.stat().st_mtime * 1000),
                            "snippet": _snippet(content, query_lower, tokens),
                            "score": score,
                        }
                    )

    results.sort(key=lambda r: (r["score"], r.get("timestamp", 0)), reverse=True)
    return results[:limit]
