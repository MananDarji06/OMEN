"""Static HTML web-fetch tool (stopgap pending Blood Browser evaluation)."""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from html.parser import HTMLParser
from typing import Any

FETCH_URL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "fetch_url",
        "description": "Fetch static HTML text from a URL (tags stripped, truncated).",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "HTTP/HTTPS URL to fetch."},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 4000)."},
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


def fetch_url(url: str, max_chars: int = 4000) -> str:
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
    text = parser.get_text()
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}...[truncated]"
