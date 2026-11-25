"""The repository hygiene check: no personal paths, emails or real-looking keys in tracked files."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_public.py"
spec = importlib.util.spec_from_file_location("check_public", SCRIPT)
check_public = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_public)


def test_flags_personal_home_paths_and_emails():
    assert check_public.findings("see C:\\Users\\alice\\project\\a.py")
    assert check_public.findings("see /home/alice/project/a.py")
    assert check_public.findings("contact alice@example-mail.com")


def test_allows_generic_placeholders():
    assert not check_public.findings("see /home/user/projects/alambique")
    assert not check_public.findings("C:\\dev\\example\\dates.py")
    assert not check_public.findings("git -c user.email=t@t commit")
    assert not check_public.findings("12345+someone@users.noreply.github.com")


def test_the_repository_itself_is_clean():
    assert check_public.scan(SCRIPT.parents[1]) == []
