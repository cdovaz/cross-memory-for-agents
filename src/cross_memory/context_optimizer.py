"""Salience-based context compaction for large conversation histories."""

import re
from typing import Any

_SALIENCE_PATTERNS = (
    re.compile(r"[A-Za-z]:\\[^\s]+|/[\w./-]+"),  # file paths
    re.compile(r"https?://\S+"),  # URLs
    re.compile(r"`[^`]+`"),  # inline code / commands
    re.compile(r"\b(error|failed|fix|decision|decisao|bug|commit|branch|test|passed)\b", re.I),
)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def _score_segment(seg: str, idx: int, total: int, query_tokens: list[str]) -> float:
    score = 1.0
    lowered = seg.lower()
    for tok in query_tokens:
        if tok in lowered:
            score += 3.0
    for pat in _SALIENCE_PATTERNS:
        if pat.search(seg):
            score += 1.5
    # Recency bias: later segments in a conversation are slightly more relevant
    if total > 1:
        score += 0.5 * (idx / (total - 1))
    return score


def optimize_context(
    text: str,
    *,
    query: str = "",
    max_tokens: int = 800,
) -> dict[str, Any]:
    """Compact a large conversation/context into a token-budgeted salience digest."""
    raw = text.strip()
    if not raw:
        return {
            "optimized_text": "",
            "original_tokens": 0,
            "optimized_tokens": 0,
            "compression_ratio": 1.0,
            "kept_segments": 0,
        }

    orig_tokens = _estimate_tokens(raw)
    if orig_tokens <= max_tokens:
        return {
            "optimized_text": raw,
            "original_tokens": orig_tokens,
            "optimized_tokens": orig_tokens,
            "compression_ratio": 1.0,
            "kept_segments": len(raw.splitlines()),
        }

    # Split into non-empty lines/segments and deduplicate
    seen: set[str] = set()
    segments: list[str] = []
    for line in raw.splitlines():
        clean = line.strip()
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            segments.append(clean)

    query_tokens = [t for t in re.split(r"\s+", query.lower().strip()) if len(t) >= 2]
    total = len(segments)
    scored = [
        (idx, seg, _score_segment(seg, idx, total, query_tokens))
        for idx, seg in enumerate(segments)
    ]
    # Pick highest salience segments within token budget
    scored.sort(key=lambda item: item[2], reverse=True)

    chosen: list[tuple[int, str]] = []
    used_tokens = 0
    for idx, seg, _ in scored:
        seg_tokens = _estimate_tokens(seg) + 1
        if used_tokens + seg_tokens > max_tokens and chosen:
            continue
        chosen.append((idx, seg))
        used_tokens += seg_tokens
        if used_tokens >= max_tokens:
            break

    # Restore chronological order
    chosen.sort(key=lambda item: item[0])
    optimized = "\n".join(seg for _, seg in chosen)
    opt_tokens = _estimate_tokens(optimized)

    return {
        "optimized_text": optimized,
        "original_tokens": orig_tokens,
        "optimized_tokens": opt_tokens,
        "compression_ratio": round(opt_tokens / max(1, orig_tokens), 3),
        "kept_segments": len(chosen),
    }
