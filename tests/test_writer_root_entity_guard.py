"""
Regression: the user's root entity must not grow by one dated log block per session.

Dec 2026: `_update_existing_entities` put the root file in every session's update set
and the generic update prompt allowed "append", so every digest added a
"↳ <date> Updates:" block. The personal root grew 69k → 198k chars in six weeks and is
loaded in full into every conversation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import git

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from diffmem.ontology.loader import load_ontology
from diffmem.writer_agent.agent import WriterAgent
from diffmem.writer_agent.root_guard import DATED_LOG_LINE, screen_root_updates

ROOT = "# Alex Core Entity\n\n### Who He Is [ALWAYS_LOAD]\nLives in Valencia.\n\n### Support Calibration\nCalm, direct.\n"
BEN = "# Ben\nWorks on FFJ.\n"


def _writer(tmp_path: Path, root: str = ROOT) -> WriterAgent:
    repo = git.Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "test").release()
    repo.config_writer().set_value("user", "email", "test@test").release()
    (tmp_path / "index.md").write_text("# index\n")
    (tmp_path / "u.md").write_text(root)
    people = tmp_path / "memories" / "people"
    people.mkdir(parents=True)
    (people / "ben.md").write_text(BEN)
    repo.git.add(A=True)
    repo.index.commit("seed")
    agent = WriterAgent(str(tmp_path), "u", "fake-key", model="test-model",
                        validate_paths=False, ontology=load_ontology("personal"))
    agent.repo = repo
    return agent


def _fake_llm(agent, monkeypatch, *, identify: dict, root_updates: list, other_updates: list | None = None):
    calls = []

    def call(system_prompt, prompt, is_json=True, model=None):
        calls.append(prompt)
        if "help identify entities" in prompt:
            return identify
        if "ROOT entity" in prompt:
            return {"updates": root_updates}
        if "File to Update" in prompt:
            return {"updates": other_updates or []}
        return "#### entry\n/END"

    monkeypatch.setattr(agent, "_call_llm", call)
    monkeypatch.setattr(agent, "_build_entity_indexes", lambda paths: None)
    monkeypatch.setattr(agent, "_rebuild_master_index", lambda: None)
    return calls


DATED = {"operation": "insert_after", "search_text": "Calm, direct.",
         "replacement_text": "  ↳ December 7, 2026 Updates: flew to Tokyo, tired."}


def test_root_is_not_sent_for_update_when_no_standing_fact_changed(tmp_path, monkeypatch):
    agent = _writer(tmp_path)
    calls = _fake_llm(agent, monkeypatch,
                      identify={"entities_to_create": [], "entities_to_update": [{"name": "ben", "type": "people"}],
                                "root_update": False},
                      root_updates=[DATED],
                      other_updates=[{"operation": "append", "replacement_text": "Shipped v2."}])
    agent.process_session("Ben shipped v2.", "s1", "2026-12-07")
    assert (tmp_path / "u.md").read_text() == ROOT
    assert not any("ROOT entity" in c for c in calls)
    assert "Shipped v2." in (tmp_path / "memories/people/ben.md").read_text()


def test_root_named_as_entity_is_skipped_without_root_update(tmp_path, monkeypatch):
    agent = _writer(tmp_path)
    monkeypatch.setattr(agent, "_resolve_entity_file_path", lambda name, kind: agent.user_file)
    calls = _fake_llm(agent, monkeypatch,
                      identify={"entities_to_create": [], "entities_to_update": [{"name": "u", "type": "people"}]},
                      root_updates=[DATED])
    agent.process_session("chat", "s1", "2026-12-07")
    assert (tmp_path / "u.md").read_text() == ROOT
    assert not any("File to Update" in c for c in calls)


def test_dated_log_on_root_is_refused_and_routed_to_timeline(tmp_path, monkeypatch):
    agent = _writer(tmp_path)
    fact = {"operation": "replace", "search_text": "Lives in Valencia.", "replacement_text": "Lives in Madrid."}
    _fake_llm(agent, monkeypatch, identify={"entities_to_create": [], "entities_to_update": [], "root_update": True},
              root_updates=[DATED, fact, {"operation": "append", "replacement_text": "- task: call Ben"}])
    agent.process_session("moved to Madrid", "s1", "2026-12-07")
    root = (tmp_path / "u.md").read_text()
    assert "Lives in Madrid." in root and "Updates" not in root and "call Ben" not in root
    timeline = (tmp_path / "timeline" / "2026-12.md").read_text()
    assert "root overflow (Session: s1)" in timeline
    assert "[dated_log]" in timeline and "flew to Tokyo" in timeline
    assert "[append]" in timeline and "call Ben" in timeline


def test_root_never_grows_past_cap_but_may_shrink():
    big = "x" * 100 + "\nOLD FACT LINE\n"
    grow = {"operation": "replace", "search_text": "OLD FACT LINE", "replacement_text": "NEW FACT LINE, much longer now"}
    shrink = {"operation": "replace", "search_text": "OLD FACT LINE", "replacement_text": "NEW"}
    refused = screen_root_updates(big, [grow], max_chars=len(big))
    assert not refused.changed and refused.refused[0]["reason"] == "size_cap"
    accepted = screen_root_updates(big, [shrink], max_chars=len(big))
    assert accepted.changed and "NEW\n" in accepted.content


def test_rewriting_an_existing_dated_block_in_place_is_allowed():
    root = "## Support\n↳ November 29, 2026 Updates: voted.\n"
    edit = {"operation": "replace", "search_text": "↳ November 29, 2026 Updates: voted.",
            "replacement_text": "↳ November 29, 2026 Updates: voted with Quelis."}
    assert screen_root_updates(root, [edit], max_chars=10_000).applied == 1


def test_dated_log_pattern_matches_the_shapes_seen_in_production():
    for line in ["  ↳ November 29, 2026 Updates: x", "↳ December 1, 2026 Update: y",
                 "- **2026-12-07** updates: z", "↳ 7 Dec 2026 — Log: w"]:
        assert DATED_LOG_LINE.search(line), line
    for line in ["↳ Evolution: managed with therapy", "- GK: Approve Ubuntu kernel update", "Born 1980."]:
        assert not DATED_LOG_LINE.search(line), line
