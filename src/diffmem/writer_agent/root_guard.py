"""Search/replace application for entity updates, and the screen every root-entity edit passes."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

DEFAULT_ROOT_MAX_CHARS = 120_000

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE = rf"(?:{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|\d{{1,2}}\s+{_MONTH}\s+\d{{4}}|\d{{4}}-\d{{2}}-\d{{2}})"
# CONTRACT: matches the dated-log lines the writer used to stack in the root, e.g. "↳ November 29, 2026 Updates:".
DATED_LOG_LINE = re.compile(
    rf"^[\s>*•↳-]*(?:\*\*)?{_DATE}(?:\*\*)?\s*[:\-–—]?\s*(?:updates?|log|changes?)\b",
    re.IGNORECASE | re.MULTILINE,
)


def root_max_chars() -> int:
    return int(os.environ.get("DIFFMEM_ROOT_MAX_CHARS", DEFAULT_ROOT_MAX_CHARS))


def apply_update(content: str, update: Dict) -> Optional[str]:
    """Return content with one search/replace update applied, or None when its anchor is missing."""
    operation = update.get("operation", "replace")
    search_text = update.get("search_text", "")
    replacement_text = update.get("replacement_text", "")
    if operation == "append":
        separator = "\n" if not content.endswith("\n") else ""
        return content + separator + replacement_text
    if not search_text or search_text not in content:
        return None
    if operation == "insert_after":
        at = content.find(search_text) + len(search_text)
        separator = "\n" if not search_text.endswith("\n") else ""
        return content[:at] + separator + replacement_text + content[at:]
    if operation == "replace":
        return content.replace(search_text, replacement_text, 1)
    return None


@dataclass
class RootScreen:
    content: str
    applied: int = 0
    refused: List[Dict] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return self.applied > 0


def _adds_dated_log(update: Dict) -> bool:
    before = len(DATED_LOG_LINE.findall(update.get("search_text", "") if update.get("operation") == "replace" else ""))
    return len(DATED_LOG_LINE.findall(update.get("replacement_text", ""))) > before


def screen_root_updates(original: str, updates: List[Dict], max_chars: int) -> RootScreen:
    """Apply only in-place root edits: no appends, no dated log blocks, no growth past max_chars.

    Refused updates come back with a reason so the caller can route their text elsewhere.
    """
    screen = RootScreen(content=original)
    for update in updates:
        reason = None
        if update.get("operation") == "append":
            reason = "append"
        elif _adds_dated_log(update):
            reason = "dated_log"
        candidate = None if reason else apply_update(screen.content, update)
        if reason is None and candidate is None:
            reason = "anchor_missing"
        elif reason is None and len(candidate) > max_chars and len(candidate) > len(screen.content):
            reason = "size_cap"
        if reason:
            screen.refused.append({"reason": reason, "update": update})
            continue
        screen.content = candidate
        screen.applied += 1
    return screen


def overflow_block(session_id: str, session_date: str, refused: List[Dict]) -> str:
    """Timeline text that keeps refused root content findable instead of losing it."""
    lines = [f"#### {session_date} root overflow (Session: {session_id})"]
    for item in refused:
        text = item["update"].get("replacement_text", "").strip()
        if text and item["reason"] != "anchor_missing":
            lines.append(f"- [{item['reason']}] {text}")
    lines.append(f"/END {session_date}")
    return "\n".join(lines) + "\n"
