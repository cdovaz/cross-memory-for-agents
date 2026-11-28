"""Centralized configuration for cross-memory."""

import os
from pathlib import Path


def get_data_dir() -> Path:
    """Return the centralized data directory (~/.cross-memory by default)."""
    env_dir = os.environ.get("CROSS_MEMORY_DIR")
    base = Path(env_dir) if env_dir else Path.home() / ".cross-memory"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_db_path(data_dir: Path | None = None) -> Path:
    """Return the SQLite database path."""
    return (data_dir or get_data_dir()) / "cross_memory.db"


def get_memories_dir(data_dir: Path | None = None) -> Path:
    """Return the centralized Markdown memories directory."""
    memories_dir = (data_dir or get_data_dir()) / "memories"
    memories_dir.mkdir(parents=True, exist_ok=True)
    return memories_dir
