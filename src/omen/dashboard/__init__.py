"""Read-only local dashboard for Omen's event bus and task queue (Brick 12)."""

from omen.dashboard.data import active_conflicts, recent_events, task_summary
from omen.dashboard.server import create_server, render_dashboard_html, run_server

__all__ = [
    "active_conflicts",
    "create_server",
    "recent_events",
    "render_dashboard_html",
    "run_server",
    "task_summary",
]
