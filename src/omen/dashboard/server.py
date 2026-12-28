"""Minimal stdlib HTTP server for Omen's local read-only dashboard."""

from __future__ import annotations

import html
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from omen.dashboard.data import active_conflicts, recent_events, task_summary

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8420


def _table(headers: list[str], rows: list[list[Any]], empty_msg: str) -> str:
    """Render a plain HTML table with escaped cell values."""
    if not rows:
        return f"<p>{html.escape(empty_msg)}</p>"
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table border='1' cellpadding='6' cellspacing='0'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_dashboard_html(
    events_db_path: Path | str | None = None,
    tasks_db_path: Path | str | None = None,
    limit: int = 20,
) -> str:
    """Render a single self-contained HTML page from events.db and tasks.db."""
    conflicts = active_conflicts(db_path=events_db_path)
    summary = task_summary(db_path=tasks_db_path)
    events = recent_events(limit=limit, db_path=events_db_path)

    conflict_rows = [[c["id"], c["timestamp"], c["project_id"], c["from_agent"], c["to_agent"], c["handing_off"]] for c in conflicts]
    task_rows = [[m, s["queued"], s["claimed"], s["done"], s["failed"]] for m, s in summary.items()]
    event_rows = [[e["id"], e["timestamp"], e["project_id"], f"{e['from_agent']} -> {e['to_agent']}", e["status"], e["completed"] or e["handing_off"]] for e in events]

    return (
        "<!doctype html><html><head><meta charset='utf-8'><title>Omen Dashboard</title></head><body>"
        "<h1>Omen Local Dashboard</h1>"
        "<h2>Active Conflicts</h2>"
        + _table(["ID", "Time", "Project", "From", "To", "Details"], conflict_rows, "No active conflicts.")
        + "<h2>Task Summary by Machine</h2>"
        + _table(["Machine", "Queued", "Claimed", "Done", "Failed"], task_rows, "No tasks recorded.")
        + "<h2>Recent Events</h2>"
        + _table(["ID", "Time", "Project", "Route", "Status", "Summary"], event_rows, "No events logged.")
        + "</body></html>"
    )


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    events_db_path: Path | str | None = None,
    tasks_db_path: Path | str | None = None,
) -> HTTPServer:
    """Build an HTTPServer bound strictly to localhost (`127.0.0.1`)."""
    if host != "127.0.0.1":
        raise ValueError("Dashboard server must bind only to 127.0.0.1.")

    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path not in ("/", "/index.html"):
                self.send_error(404, "Not Found")
                return
            payload = render_dashboard_html(events_db_path=events_db_path, tasks_db_path=tasks_db_path).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return HTTPServer((host, port), DashboardHandler)


def run_server(
    port: int = DEFAULT_PORT,
    events_db_path: Path | str | None = None,
    tasks_db_path: Path | str | None = None,
) -> None:
    """Start the local dashboard server on http://127.0.0.1:8420/."""
    server = create_server(host=DEFAULT_HOST, port=port, events_db_path=events_db_path, tasks_db_path=tasks_db_path)
    print(f"Omen dashboard serving at http://{DEFAULT_HOST}:{port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
