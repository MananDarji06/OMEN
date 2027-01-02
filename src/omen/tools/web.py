"""Web-fetch tool with static-first auto-escalation to Blood Browser."""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from omen.tools.shell import run_shell

FETCH_URL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "fetch_url",
        "description": "Fetch text from a URL (auto-escalates from static HTML to Blood Browser if needed).",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "HTTP/HTTPS URL to fetch."},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 4000)."},
                "backend": {
                    "type": "string",
                    "enum": ["auto", "static", "blood_browser"],
                    "description": "Fetch backend: auto (static-first, escalate on JS/errors), static, or blood_browser.",
                },
            },
            "required": ["url"],
        },
    },
}


class _TextExtractor(HTMLParser):
    """Strip HTML tags and ignore script/style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            text = data.strip()
            if text:
                self._chunks.append(text)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._chunks)).strip()


def _truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else f"{text[:max_chars]}...[truncated]"


def _fetch_static(url: str, max_chars: int = 4000) -> str:
    """Fetch static HTML from `url`, strip tags, and truncate.

    Static HTML only — stopgap pending the Blood Browser evaluation.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "OMEN-Research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            charset = resp.headers.get_content_charset() or "utf-8"
            raw_html = resp.read().decode(charset, errors="replace")
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, ValueError) as exc:
        return f"Error fetching {url}: {exc}"

    parser = _TextExtractor()
    parser.feed(raw_html)
    parser.close()
    return _truncate(parser.get_text(), max_chars)


def _fetch_via_blood_browser(url: str, max_chars: int = 4000, db_path: Path | str | None = None) -> str:
    """Fetch `url` as markdown via Blood Browser CLI (logged as shell_exec in events.db)."""
    out = run_shell(f'npx -y @context-dot-dev/blood-browser markdown "{url}"', timeout_seconds=30, db_path=db_path)
    return _truncate(out, max_chars)


def fetch_url(url: str, max_chars: int = 4000, backend: str = "auto", db_path: Path | str | None = None) -> str:
    """Fetch `url` via `static`, `blood_browser`, or `auto` (static-first with escalation)."""
    mode = (backend or "auto").strip().lower()
    if mode == "static":
        return f"[via: static] {_fetch_static(url, max_chars=max_chars)}"
    if mode == "blood_browser":
        return f"[via: blood_browser] {_fetch_via_blood_browser(url, max_chars=max_chars, db_path=db_path)}"

    static_res = _fetch_static(url, max_chars=max_chars)
    if static_res.startswith("Error fetching ") or len(static_res.strip()) < 200:
        bb_res = _fetch_via_blood_browser(url, max_chars=max_chars, db_path=db_path)
        return f"[via: blood_browser] {bb_res}"
    return f"[via: static] {static_res}"
