"""Datetime helpers."""

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

STR_FORMAT: Final = "%Y-%m-%d %H:%M:%S UTC"

logger: Final = logging.getLogger(__name__)


def conversation_filename(timestamp: float | str | None, conversation_id: str) -> str:
    """Build a filename from the UTC creation time and conversation identifier.

    Missing or invalid timestamps fall back to the identifier alone. ISO
    timestamps without a timezone are treated as UTC.
    """
    if Path(conversation_id).name != conversation_id or conversation_id in {
        "",
        ".",
        "..",
    }:
        msg = "Conversation identifier must be a filename."
        raise ValueError(msg)

    if timestamp is None:
        logger.warning(
            "Missing creation timestamp for %s; using identifier filename",
            conversation_id,
        )
        return f"{conversation_id}.md"

    try:
        if isinstance(timestamp, str):
            dt = datetime.fromisoformat(timestamp)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
        else:
            dt = datetime.fromtimestamp(timestamp, tz=UTC)
        created = dt.astimezone(UTC).strftime("%Y-%m-%d %H.%M.%S")
    except ValueError, TypeError, OverflowError, OSError:
        logger.warning(
            "Missing or invalid creation timestamp for %s; using identifier filename",
            conversation_id,
        )
        return f"{conversation_id}.md"
    return f"{created} {conversation_id}.md"


def unix_timestamp_to_str(timestamp: float) -> str:
    """Convert a Unix timestamp to a human-readable string.

    Args:
        timestamp: Unix timestamp as a float.

    Returns:
        Formatted timestamp string in the format `YYYY-MM-DD HH:MM:SS UTC`.
    """
    dt = datetime.fromtimestamp(timestamp, tz=UTC)
    return dt.strftime(STR_FORMAT)


def iso_timestamp_to_str(timestamp_str: str) -> str:
    """Convert an ISO 8601 timestamp to a human-readable string.

    Args:
        timestamp_str: ISO 8601 formatted timestamp string.

    Returns:
        Formatted timestamp string in the format `YYYY-MM-DD HH:MM:SS UTC`.
    """
    timestamp = datetime.fromisoformat(timestamp_str)
    return timestamp.strftime(STR_FORMAT)
