"""Replay a user's real root-entity history through the root guard, read-only.

Each commit's root diff is turned into search/replace updates and applied to a simulated
root with screen_root_updates. Prints one TSV row per commit and the growth totals.

    python scripts/replay_root_guard.py --git-dir <repo or bare mirror> --ref <branch> \
        --path <user_id>.md --since 2026-12-01 [--cap 120000]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from diffmem.writer_agent.root_guard import root_max_chars, screen_root_updates  # noqa: E402


def git(git_dir: str, *args: str) -> str:
    return subprocess.run(["git", f"--git-dir={git_dir}", *args], check=True, capture_output=True, text=True).stdout


def show(git_dir: str, rev: str, path: str) -> str:
    try:
        return git(git_dir, "show", f"{rev}:{path}")
    except subprocess.CalledProcessError:
        return ""


def updates_from_diff(before: str, after: str) -> list[dict]:
    a, b = before.splitlines(keepends=True), after.splitlines(keepends=True)
    updates = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        new = "".join(b[j1:j2])
        if tag in ("replace", "delete"):
            updates.append({"operation": "replace", "search_text": "".join(a[i1:i2]), "replacement_text": new})
        elif tag == "insert" and i1 > 0:
            updates.append({"operation": "insert_after", "search_text": a[i1 - 1], "replacement_text": new})
        elif tag == "insert" and a:
            updates.append({"operation": "replace", "search_text": a[0], "replacement_text": new + a[0]})
    return [u for u in updates if u["search_text"].strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--git-dir", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--since", required=True)
    ap.add_argument("--cap", type=int, default=root_max_chars())
    args = ap.parse_args()

    commits = git(args.git_dir, "log", "--reverse", f"--since={args.since}", "--format=%h %cI", args.ref, "--", args.path).split("\n")
    commits = [c.split() for c in commits if c.strip()]
    if not commits:
        print("REPLAY_EMPTY: no commits touch the root in range")
        return 1
    sim = show(args.git_dir, f"{commits[0][0]}~1", args.path)
    start = len(sim)
    reasons: Counter = Counter()
    actual_total = 0
    print("commit\tdate\tsession\tactual_delta\tguarded_delta\trefused")
    for sha, date in commits:
        before, after = show(args.git_dir, f"{sha}~1", args.path), show(args.git_dir, sha, args.path)
        sessions = [f for f in git(args.git_dir, "show", "--name-only", "--format=", sha).split("\n") if f.startswith("sessions/")]
        screen = screen_root_updates(sim, updates_from_diff(before, after), args.cap)
        refused = Counter(item["reason"] for item in screen.refused)
        reasons.update(refused)
        delta = len(screen.content) - len(sim)
        actual_total += len(after) - len(before)
        sim = screen.content
        print(f"{sha}\t{date[:16]}\t{sessions[0] if sessions else '-'}\t{len(after) - len(before)}\t{delta}\t{dict(refused)}")
    print(f"REPLAY_DONE: commits={len(commits)} cap={args.cap} start_chars={start} "
          f"actual_growth={actual_total} guarded_growth={len(sim) - start} refused={dict(reasons)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
