"""
Asynchronous Notification Handler for Smart Parking System.

Dispatches parking availability updates and improper parking alerts on a
non-blocking background worker thread via Telegram Bot API, with automatic
fallback to native desktop toast notifications via `plyer`.
"""

from __future__ import annotations

import os
import queue
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

import requests
from dotenv import load_dotenv

try:
    from plyer import notification as plyer_notification
except Exception:  # pragma: no cover - optional runtime backend
    plyer_notification = None

load_dotenv()


@dataclass
class NotificationEvent:
    """Record of a dispatched or queued notification for UI logging."""

    timestamp: str
    event_type: str  # "UPDATE" | "VIOLATION"
    channel: str     # "Telegram" | "Desktop" | "Disabled"
    message: str
    status: str      # "Sent" | "Failed" | "Queued"


class NotificationHandler:
    """Thread-safe, non-blocking notification dispatcher."""

    def __init__(
        self,
        telegram_token: str | None = None,
        telegram_chat_id: str | None = None,
        enabled: bool = True,
        max_log_entries: int = 100,
    ) -> None:
        self._lock = threading.Lock()
        self.telegram_token = (
            telegram_token if telegram_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
        ).strip()
        self.telegram_chat_id = (
            telegram_chat_id if telegram_chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")
        ).strip()
        self.enabled = enabled

        self._queue: queue.Queue[tuple[str, str, str]] = queue.Queue()
        self._events: deque[NotificationEvent] = deque(maxlen=max_log_entries)
        self._stop_event = threading.Event()

        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="ParkingNotifier")
        self._worker.start()

    def configure(
        self,
        enabled: bool,
        telegram_token: str = "",
        telegram_chat_id: str = "",
    ) -> None:
        """Update notification settings dynamically from the UI."""
        with self._lock:
            self.enabled = enabled
            self.telegram_token = telegram_token.strip()
            self.telegram_chat_id = telegram_chat_id.strip()

    def get_events(self) -> list[NotificationEvent]:
        """Return a snapshot of recent notification events (newest first)."""
        with self._lock:
            return list(reversed(self._events))

    def clear_events(self) -> None:
        """Clear the in-memory notification log."""
        with self._lock:
            self._events.clear()

    def notify_spots_freed(
        self, freed_ids: Sequence[str], total_free: int, total_slots: int
    ) -> str:
        """Queue a single or multi-spot freed alert without blocking and return the message."""
        if not freed_ids:
            return ""
        formatted = ", ".join(f"#{sid}" for sid in freed_ids)
        verb = "is" if len(freed_ids) == 1 else "are"
        message = f"Spot {formatted} {verb} now FREE | Total Free: {total_free}/{total_slots}"
        self._enqueue("UPDATE", "Parking Spot Freed", message)
        return message

    def notify_spot_freed(self, spot_id: str, total_free: int, total_slots: int) -> str:
        """Queue a specific spot-freed alert without blocking."""
        return self.notify_spots_freed([spot_id], total_free, total_slots)

    def notify_parking_update(self, free_slots: Sequence[str], total_slots: int) -> None:
        """Queue a free-slot availability update without blocking."""
        slots_str = ", ".join(free_slots) if free_slots else "None"
        message = f"Parking Update: {len(free_slots)}/{total_slots} spots free -> [{slots_str}]"
        self._enqueue("UPDATE", "Parking Availability Update", message)

    def notify_improper_parking(self, improper_slots: Sequence[str]) -> None:
        """Queue an improper parking violation alert without blocking."""
        if not improper_slots:
            return
        slots_str = ", ".join(improper_slots)
        message = f"Improper Parking Alert: Vehicle overlapping slots [{slots_str}]"
        self._enqueue("VIOLATION", "Improper Parking Alert", message)

    def _enqueue(self, event_type: str, title: str, message: str) -> None:
        with self._lock:
            if not self.enabled:
                return
        self._queue.put((event_type, title, message))

    def _worker_loop(self) -> None:
        """Background thread loop that processes queued notifications."""
        while not self._stop_event.is_set():
            try:
                event_type, title, message = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                channel, status = self._dispatch(title, message)
                event = NotificationEvent(
                    timestamp=datetime.now().strftime("%H:%M:%S"),
                    event_type=event_type,
                    channel=channel,
                    message=message,
                    status=status,
                )
                with self._lock:
                    self._events.append(event)
            finally:
                self._queue.task_done()

    def _dispatch(self, title: str, message: str) -> tuple[str, str]:
        """Send via Telegram if configured; otherwise fall back to desktop toast."""
        with self._lock:
            token = self.telegram_token
            chat_id = self.telegram_chat_id

        if token and chat_id:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            try:
                resp = requests.post(
                    url,
                    json={"chat_id": chat_id, "text": message},
                    timeout=5,
                )
                if resp.ok:
                    return "Telegram", "Sent"
                return "Telegram", f"Failed ({resp.status_code})"
            except requests.RequestException:
                return "Telegram", "Failed (Network)"

        if plyer_notification is not None:
            try:
                plyer_notification.notify(
                    title=title,
                    message=message,
                    app_name="Smart Parking Monitor",
                    timeout=5,
                )
                return "Desktop", "Sent"
            except Exception:
                return "Desktop", "Failed"

        return "Desktop", "Unavailable"

    def close(self) -> None:
        """Signal the background worker thread to stop."""
        self._stop_event.set()
