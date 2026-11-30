"""Fake ``binaryninja.log``: records every message in ``messages``."""

from __future__ import annotations

from typing import Any

messages: list[tuple[str, str]] = []
"""``(level, text)`` for every message logged."""


def _record(level: str, text: Any) -> None:
    messages.append((level, str(text)))


def log_debug(text: Any, logger: str = "") -> None:
    _record("debug", text)


def log_info(text: Any, logger: str = "") -> None:
    _record("info", text)


def log_warn(text: Any, logger: str = "") -> None:
    _record("warn", text)


def log_error(text: Any, logger: str = "") -> None:
    _record("error", text)


def log_alert(text: Any, logger: str = "") -> None:
    _record("alert", text)


def reset() -> None:
    messages.clear()


def find(level: str | None = None, contains: str = "") -> list[str]:
    """Logged texts filtered by level and substring."""
    return [text for lvl, text in messages if (level is None or lvl == level) and contains in text]
