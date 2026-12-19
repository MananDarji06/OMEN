"""Tests for Brick 5: Priority task queue + Remote YasMan GPU & WoL bridge."""

from __future__ import annotations

import sqlite3
import urllib.error
from unittest.mock import MagicMock

import pytest

from omen.agents.coder import run_coder
from omen.db.task_queue import claim_next_task, complete_task, enqueue_task, init_tasks_db
from omen.network.yasman_bridge import build_magic_packet, check_yasman_health, wake_yasman


def test_task_queue_wal_mode_and_priority_claim_complete(tmp_path) -> None:
    """tasks.db uses WAL mode, claims highest priority first, and completes tasks."""
    db_path = init_tasks_db(tmp_path / "tasks.db")
    with sqlite3.connect(db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert mode.lower() == "wal"

    low_id = enqueue_task("omen", "coder", "low task", priority=1, assigned_machine="yasman", db_path=db_path)
    high_id = enqueue_task("omen", "coder", "high task", priority=10, assigned_machine="yasman", db_path=db_path)
    spare_id = enqueue_task("omen", "researcher", "spare task", priority=99, assigned_machine="spare", db_path=db_path)

    first = claim_next_task("yasman", db_path=db_path)
    assert first is not None
    assert first["id"] == high_id
    assert first["status"] == "running"

    second = claim_next_task("yasman", db_path=db_path)
    assert second is not None
    assert second["id"] == low_id
    assert claim_next_task("yasman", db_path=db_path) is None

    assert complete_task(high_id, status="done", db_path=db_path) is True
    assert complete_task(low_id, status="failed", db_path=db_path) is True

    spare_task = claim_next_task("spare", db_path=db_path)
    assert spare_task is not None and spare_task["id"] == spare_id


def test_magic_packet_construction_and_udp_dispatch(monkeypatch) -> None:
    """build_magic_packet returns 102 bytes and wake_yasman broadcasts UDP port 9."""
    mac = "aa:bb:cc:dd:ee:ff"
    packet = build_magic_packet(mac)
    assert len(packet) == 102
    assert packet == (b"\xff" * 6) + (bytes.fromhex("aabbccddeeff") * 16)

    with pytest.raises(ValueError):
        build_magic_packet("not-a-mac")

    fake_sock = MagicMock()
    fake_cm = MagicMock()
    fake_cm.__enter__.return_value = fake_sock
    fake_cm.__exit__.return_value = False
    monkeypatch.setattr("omen.network.yasman_bridge.socket.socket", lambda *a, **kw: fake_cm)

    sent = wake_yasman(mac_address="AA-BB-CC-DD-EE-FF", broadcast_ip="100.64.0.255")
    assert sent == packet
    fake_sock.sendto.assert_called_once_with(packet, ("100.64.0.255", 9))


def test_check_yasman_health_online_and_offline(monkeypatch) -> None:
    """check_yasman_health pings /api/tags and handles online/offline cleanly."""
    seen_urls: list[str] = []

    class _OkResp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False

    def fake_urlopen_ok(url: str, timeout: float = 2.0):
        seen_urls.append(url)
        return _OkResp()

    monkeypatch.setattr("omen.network.yasman_bridge.urllib.request.urlopen", fake_urlopen_ok)
    assert check_yasman_health(url="http://100.64.0.10:11434/") is True
    assert seen_urls == ["http://100.64.0.10:11434/api/tags"]

    def fake_urlopen_fail(url: str, timeout: float = 2.0):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("omen.network.yasman_bridge.urllib.request.urlopen", fake_urlopen_fail)
    assert check_yasman_health(url="http://100.64.0.10:11434") is False


def test_coder_routes_to_yasman_ollama_url_with_keep_alive_zero(tmp_path, monkeypatch) -> None:
    """agents/coder.py constructs ollama.Client(host=YASMAN_OLLAMA_URL) and passes keep_alive=0."""
    monkeypatch.setenv("YASMAN_OLLAMA_URL", "http://100.77.88.99:11434")
    created_hosts: list[str | None] = []
    mock_client = MagicMock()
    mock_client.chat.return_value = {"message": {"content": "def ok(): return True"}}

    def fake_client(*, host=None, **kwargs):
        created_hosts.append(host)
        return mock_client

    monkeypatch.setattr("omen.agents.coder.ollama.Client", fake_client)
    output = run_coder("write ok()", db_path=tmp_path / "events.db")
    assert "def ok():" in output
    assert created_hosts == ["http://100.77.88.99:11434"]
    assert mock_client.chat.call_args.kwargs["keep_alive"] == 0
