"""Repository hygiene: tracked files must not carry personal paths, emails or data files.

    python scripts/check_public.py      # exit 1 and list findings if anything is found

Allowed on purpose: the `/home/user/...` placeholder, Windows paths outside `C:\\Users`,
`t@t`-style test identities and GitHub noreply addresses.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS = [
    (
        "windows home path",
        re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+(?!Public\b)[A-Za-z0-9._-]+", re.I),
    ),
    ("unix home path", re.compile(r"/home/(?!user\b)[a-z0-9._-]+/")),
    (
        "email address",
        re.compile(
            # not right after ":" or "/": `user:password@host` in a URL is a credential, not an
            # email, and the scrub tests use fake ones on purpose
            r"(?<![:/])\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)"
            r"[A-Za-z0-9-]+\.[A-Za-z]{2,}\b"
        ),
    ),
]
DATA_SUFFIXES = {".db", ".db-wal", ".db-shm", ".gguf", ".safetensors", ".kld"}
SKIP = {"LICENSE", "scripts/check_public.py", "tests/test_check_public.py"}


def findings(text: str) -> list[str]:
    """Kinds of personal data found in `text`."""
    return [kind for kind, rx in PATTERNS if rx.search(text)]


def tracked_files(root: Path) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    return [root / line for line in out.splitlines() if line]


def scan(root: Path) -> list[str]:
    problems = []
    for path in tracked_files(root):
        rel = path.relative_to(root).as_posix()
        if rel in SKIP:
            continue
        if path.suffix in DATA_SUFFIXES:
            problems.append(f"{rel}: data file must not be tracked")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for kind in findings(line):
                problems.append(f"{rel}:{n}: {kind}")
    return problems


def main() -> int:
    problems = scan(Path(__file__).resolve().parents[1])
    for p in problems:
        print(p)
    if problems:
        print(f"{len(problems)} finding(s)")
        return 1
    print("clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
