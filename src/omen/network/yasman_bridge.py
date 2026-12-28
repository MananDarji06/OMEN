"""Remote YasMan GPU bridge and Wake-on-LAN utilities (Brick 5)."""

from __future__ import annotations

import os
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path

from omen.db.event_bus import _load_env_file

DEFAULT_YASMAN_URL = "http://127.0.0.1:11434"
DEFAULT_YASMAN_MAC = "00:00:00:00:00:00"
DEFAULT_BROADCAST_IP = "255.255.255.255"
WOL_PORT = 9


def get_yasman_url(env_path: Path | None = None) -> str:
    """Return YASMAN_OLLAMA_URL from env/.env without a trailing slash."""
    _load_env_file(env_path)
    raw = os.environ.get("YASMAN_OLLAMA_URL", "").strip()
    return (raw or DEFAULT_YASMAN_URL).rstrip("/")


def get_yasman_mac(env_path: Path | None = None) -> str:
    """Return YASMAN_MAC from env/.env."""
    _load_env_file(env_path)
    raw = os.environ.get("YASMAN_MAC", "").strip()
    return raw or DEFAULT_YASMAN_MAC


def get_yasman_broadcast_ip(env_path: Path | None = None) -> str:
    """Return YASMAN_BROADCAST_IP from env/.env."""
    _load_env_file(env_path)
    raw = os.environ.get("YASMAN_BROADCAST_IP", "").strip()
    return raw or DEFAULT_BROADCAST_IP


def build_magic_packet(mac_address: str) -> bytes:
    """Build a 102-byte Wake-on-LAN magic packet for the given MAC address."""
    cleaned = re.sub(r"[:\-\s]", "", mac_address.strip())
    if len(cleaned) != 12 or not re.fullmatch(r"[0-9a-fA-F]{12}", cleaned):
        raise ValueError(f"Invalid MAC address: {mac_address!r}")
    mac_bytes = bytes.fromhex(cleaned)
    return (b"\xff" * 6) + (mac_bytes * 16)


def wake_yasman(
    mac_address: str | None = None,
    broadcast_ip: str | None = None,
    port: int = WOL_PORT,
    env_path: Path | None = None,
) -> bytes:
    """Send a Wake-on-LAN UDP magic packet to YasMan on port 9."""
    mac = mac_address or get_yasman_mac(env_path=env_path)
    ip = broadcast_ip or get_yasman_broadcast_ip(env_path=env_path)
    packet = build_magic_packet(mac)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.sendto(packet, (ip, port))
    return packet


def check_yasman_health(
    url: str | None = None,
    timeout: float = 2.0,
    env_path: Path | None = None,
) -> bool:
    """Ping {YASMAN_OLLAMA_URL}/api/tags to check if YasMan's Ollama is awake."""
    base_url = (url or get_yasman_url(env_path=env_path)).rstrip("/")
    tags_url = f"{base_url}/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=timeout) as resp:
            return getattr(resp, "status", 200) == 200
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False


def ensure_yasman_awake(
    env_path: Path | None = None,
    timeout_seconds: float = 30.0,
    poll_interval: float = 2.0,
) -> bool:
    """Return True if YasMan is healthy; otherwise send WoL and poll until timeout."""
    if check_yasman_health(env_path=env_path):
        return True
    wake_yasman(env_path=env_path)
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        time.sleep(poll_interval)
        if check_yasman_health(env_path=env_path):
            return True
    return False
