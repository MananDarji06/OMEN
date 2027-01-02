"""Tests for Brick 17: Omen agent extraction and umbrella fetch_url routing."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock

from omen.agents.omen import DEFAULT_OMEN_MODEL, build_chat_reply, synthesize_task_reply
from omen.db.event_bus import init_db
from omen.tools import web as web_mod
from omen.tools.web import FETCH_URL_SCHEMA, fetch_url


class _BigHtmlHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"<html><body><article>" + (b"Substantial static content. " * 20) + b"</article></body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def test_build_chat_reply_and_synthesize_task_reply_isolated(tmp_path):
    assert DEFAULT_OMEN_MODEL == "gemma3:4b"
    soul = tmp_path / "soul.md"
    soul.write_text("You are Omen.", encoding="utf-8")
    events_db = init_db(tmp_path / "events.db")

    chat_client = MagicMock()
    chat_client.chat.return_value = {"message": {"content": "Yo, all good."}}
    reply = build_chat_reply(
        "status?",
        chat_client,
        DEFAULT_OMEN_MODEL,
        soul_path=soul,
        db_path=events_db,
        docs_dir=tmp_path / "memory",
        chroma_dir=tmp_path / "chroma",
    )
    assert reply == "Yo, all good."
    msgs = chat_client.chat.call_args.kwargs["messages"]
    assert "[LIVE SYSTEM STATE]" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": "status?"}

    synth_client = MagicMock()
    synth_client.chat.return_value = {"message": {"content": "Synthesized."}}
    synth = synthesize_task_reply(
        [("Coder", "add fn", "def fn(): pass")],
        "Guardian flagged 1 finding(s):\n- issue",
        synth_client,
        DEFAULT_OMEN_MODEL,
    )
    assert synth == "Synthesized."
    prompt = synth_client.chat.call_args.kwargs["messages"][-2]["content"]
    assert "Coder output:\ndef fn(): pass" in prompt
    assert "[GUARDIAN REPORT]" in prompt


def test_fetch_url_auto_escalation_on_short_or_error(monkeypatch):
    monkeypatch.setattr(web_mod, "_fetch_static", lambda url, max_chars=4000: "Loading JS...")
    monkeypatch.setattr(web_mod, "_fetch_via_blood_browser", lambda url, max_chars=4000, db_path=None: "# Rendered")
    res_short = fetch_url("https://spa.example.com")
    assert res_short == "[via: blood_browser] # Rendered"

    monkeypatch.setattr(web_mod, "_fetch_static", lambda url, max_chars=4000: "Error fetching https://x: 403")
    res_err = fetch_url("https://x")
    assert res_err == "[via: blood_browser] # Rendered"


def test_fetch_url_real_server_stays_static_without_escalation(monkeypatch):
    bb_called = []
    monkeypatch.setattr(web_mod, "_fetch_via_blood_browser", lambda *a, **kw: bb_called.append(True) or "bb")

    server = HTTPServer(("127.0.0.1", 0), _BigHtmlHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        res = fetch_url(f"http://127.0.0.1:{port}/")
        assert res.startswith("[via: static] Substantial static content.")
        assert bb_called == []
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_url_forced_backends_bypass_auto(monkeypatch):
    assert FETCH_URL_SCHEMA["function"]["parameters"]["properties"]["backend"]["enum"] == [
        "auto",
        "static",
        "blood_browser",
    ]
    static_calls, bb_calls = [], []
    monkeypatch.setattr(web_mod, "_fetch_static", lambda url, max_chars=4000: static_calls.append(url) or "tiny")
    monkeypatch.setattr(
        web_mod, "_fetch_via_blood_browser", lambda url, max_chars=4000, db_path=None: bb_calls.append(url) or "bb"
    )

    assert fetch_url("https://a.test", backend="static") == "[via: static] tiny"
    assert static_calls == ["https://a.test"] and bb_calls == []

    assert fetch_url("https://b.test", backend="blood_browser") == "[via: blood_browser] bb"
    assert bb_calls == ["https://b.test"] and len(static_calls) == 1
