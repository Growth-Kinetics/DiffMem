"""Regression: every cue and alias reaches callers as text, whatever YAML or JSON typed it.

Dec 2026: a bare `- 2026` hard cue parsed as int and crashed the writer's master-index
rebuild (`', '.join`), leaving session afb8ef12 uncommitted. The consolidator joins cues too.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from diffmem.frontmatter import extract_semantic_index


def test_frontmatter_numeric_cues_and_aliases_become_text():
    si = extract_semantic_index("---\nname: X\naliases:\n- 007\n- 1.5\nhard_cues:\n- 2026\n- true\nsoft_cues: [a, 3]\n---\nbody\n")
    for key in ("aliases", "hard_cues", "soft_cues"):
        assert all(isinstance(c, str) for c in si[key]), key
    assert si["hard_cues"] == ["2026", "True"]
    assert ", ".join(si["soft_cues"]) == "a, 3"


def test_legacy_json_block_numeric_cues_become_text():
    si = extract_semantic_index("# X\n\n## SEMANTIC INDEX\n" + json.dumps({"name": "X", "hard_cues": ["a", 2026]}) + "\n")
    assert si["hard_cues"] == ["a", "2026"]


def test_non_cue_fields_keep_their_types():
    si = extract_semantic_index("---\nname: X\nstrength: 3\nhard_cues: [a]\n---\nbody\n")
    assert si["strength"] == 3
