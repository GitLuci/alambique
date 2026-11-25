"""Path resolution.

All state lives in a single directory (`ALAMBIQUE_HOME`, default `~/.alambique`):
one SQLite file plus exports and runs. Backup = copy the folder.
"""

from __future__ import annotations

import os
from pathlib import Path


def alambique_home() -> Path:
    home = os.environ.get("ALAMBIQUE_HOME")
    path = Path(home) if home else Path.home() / ".alambique"
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return alambique_home() / "alambique.db"


def claude_projects_dir() -> Path:
    """Directory where Claude Code writes its JSONL transcripts."""
    override = os.environ.get("ALAMBIQUE_CLAUDE_PROJECTS")
    return Path(override) if override else Path.home() / ".claude" / "projects"
