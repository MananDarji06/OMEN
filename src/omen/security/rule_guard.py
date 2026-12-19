"""Controlled git-committing guard for protected rule and identity files."""

from __future__ import annotations

import subprocess
from pathlib import Path

ALLOWED_FILENAMES = {"AGENTS.md", "soul.md"}


def is_allowed_rule_file(target_path: Path | str) -> bool:
    """Return True only for AGENTS.md, soul.md, or markdown files under rules/."""
    path = Path(target_path)
    if path.name.startswith(".env"):
        return False
    if path.name in ALLOWED_FILENAMES:
        return True
    return path.parent.name == "rules" and path.suffix.lower() == ".md"


def _inside_git_repo(cwd: Path) -> bool:
    """Check whether `cwd` is inside an initialized git work tree."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and proc.stdout.strip() == "true"
    except OSError:
        return False


def update_protected_file(
    target_path: Path | str,
    addition: str,
    reason: str,
    repo_dir: Path | None = None,
) -> Path:
    """Append an approved rule to a protected file and git-commit if in a repo."""
    target = Path(target_path).resolve()
    if not is_allowed_rule_file(target):
        raise PermissionError(f"Refused to modify unprotected or forbidden file: {target.name}")
    clean_addition = addition.strip()
    clean_reason = reason.strip()
    if not clean_addition:
        raise ValueError("addition must not be empty.")
    if not clean_reason:
        raise ValueError("reason must not be empty.")

    target.parent.mkdir(parents=True, exist_ok=True)
    existing = target.read_text(encoding="utf-8") if target.exists() else ""
    prefix = "" if (not existing or existing.endswith("\n")) else "\n"
    target.write_text(f"{existing}{prefix}{clean_addition}\n", encoding="utf-8")

    cwd = (repo_dir or target.parent).resolve()
    if _inside_git_repo(cwd):
        subprocess.run(["git", "add", str(target)], cwd=cwd, check=True, capture_output=True, text=True)
        subprocess.run(
            ["git", "commit", "-m", f"guard: update {target.name} ({clean_reason})"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    return target
