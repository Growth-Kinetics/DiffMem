"""
Regression: the writer's master index must read v2 frontmatter descriptors.

Nov 2026: `_rebuild_master_index` only recognised the legacy `## SEMANTIC INDEX`
block, so every frontmatter-only entity (all files written since ontology-v2) was
re-indexed with one LLM call on every session and still left out of index.md.
At ~300 such files a write took 20-35 min, past Hatchet's 15 min timeout, and the
writes queued behind it failed unstarted.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import git

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from diffmem.ontology.loader import load_ontology
from diffmem.writer_agent.agent import WriterAgent


def _writer(tmp_path: Path, files: dict[str, str]) -> WriterAgent:
    repo = git.Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "test").release()
    repo.config_writer().set_value("user", "email", "test@test").release()
    (tmp_path / "index.md").write_text("# index\n")
    people = tmp_path / "memories" / "people"
    people.mkdir(parents=True)
    for name, text in files.items():
        (people / f"{name}.md").write_text(text)
    repo.git.add(A=True)
    repo.index.commit("seed")
    return WriterAgent(
        str(tmp_path), "u", "fake-key", model="test-model",
        validate_paths=False, ontology=load_ontology("personal"),
    )


def _index_entries(tmp_path: Path) -> dict[str, dict]:
    text = (tmp_path / "index.md").read_text()
    entries = [ast.literal_eval("{" + m + "}") for m in re.findall(r"```\{(.+?)\}```", text, re.DOTALL)]
    return {e["name"]: e for e in entries}


FRONTMATTER = "---\nname: Ana\ntype: person\nstrength: High\nsince: 2026-11-28\n---\n\n# Ana\nbody\n"
LEGACY = "# Ben\nbody\n\n## SEMANTIC INDEX\n" + json.dumps({"name": "Ben", "type": "person"}) + "\n"
BARE = "# Cy\nbody\n"


def test_frontmatter_and_legacy_entities_are_indexed_without_llm(tmp_path, monkeypatch):
    agent = _writer(tmp_path, {"ana": FRONTMATTER, "ben": LEGACY})
    rebuilt: list[Path] = []
    monkeypatch.setattr(agent, "_build_entity_indexes", lambda paths: rebuilt.extend(paths))

    agent._rebuild_master_index()

    assert rebuilt == []
    entries = _index_entries(tmp_path)
    assert set(entries) == {"Ana", "Ben"}
    assert entries["Ana"]["file"] == "memories/people/ana.md"
    assert entries["Ana"]["since"] == "2026-11-28"


def test_entity_without_descriptor_is_indexed_once_and_listed(tmp_path, monkeypatch):
    agent = _writer(tmp_path, {"cy": BARE})

    def fake_build(paths):
        for p in paths:
            p.write_text("---\nname: Cy\ntype: person\n---\n\n" + p.read_text())

    monkeypatch.setattr(agent, "_build_entity_indexes", fake_build)
    agent._rebuild_master_index()

    assert set(_index_entries(tmp_path)) == {"Cy"}


NUMERIC_CUE = "---\nname: Dee\ntype: concept\nhard_cues:\n- Support Calibration\n- Updates\n- 2026\n---\n\n# Dee\nbody\n"


def test_numeric_yaml_cue_does_not_crash_index_rebuild(tmp_path, monkeypatch):
    agent = _writer(tmp_path, {"dee": NUMERIC_CUE})
    monkeypatch.setattr(agent, "_build_entity_indexes", lambda paths: None)

    agent._rebuild_master_index()

    assert _index_entries(tmp_path)["Dee"]["hard_cues"] == ["Support Calibration", "Updates", "2026"]
