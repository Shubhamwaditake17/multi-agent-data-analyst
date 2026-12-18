"""Helpers shared by the agents."""
from __future__ import annotations

from typing import Any


def format_history(history: list[dict[str, Any]] | None, limit: int = 3) -> str:
    """Render the last few turns so follow-up questions have context."""
    if not history:
        return ""
    lines = []
    for turn in history[-limit:]:
        lines.append(
            f"- Q: {turn.get('question', '')}\n  [{turn.get('language', '')}] {str(turn.get('code', ''))[:600]}\n"
            f"  Result: {turn.get('summary', '')}"
        )
    return "Previous turns in this conversation (the new question may refer to them):\n" + "\n".join(lines)
