"""Run: python -m pytest -q test_skills.py   (or: python test_skills.py)"""
import sys, types, tempfile, textwrap
from pathlib import Path
for m in ("mlx_whisper", "sounddevice"):
    try: __import__(m)
    except Exception: sys.modules[m] = types.ModuleType(m)

import skills as sk
from junior_tools import BASE_TOOLS, TOOLS
REGISTRY = {**BASE_TOOLS, **TOOLS}
SET = sk.load(REGISTRY)


def test_every_tool_has_exactly_one_owner():
    assert set(SET.owner) == set(REGISTRY)


def test_every_example_selects_its_own_skill():
    # keeps the skill files honest: if a trigger regresses, this fails
    for s in SET.skills.values():
        for ex in s.examples:
            assert s.name in SET.select(ex, file_selected=True), (s.name, ex)


def test_guard_vetoes_cross_skill_plans():
    plan = {"actions": [{"tool": "find_file", "arguments": {"query": "keys"}}]}
    ok, bad = SET.allows(plan, SET.select("i need to find my keys"))
    assert not ok and bad == "find_file"
    ok, _ = SET.allows(plan, SET.select("find resume pdf"))
    assert ok


def test_file_followups_need_a_selected_file():
    assert "documents" not in SET.select("summarize it", file_selected=False)
    assert "documents" in SET.select("summarize it", file_selected=True)


def test_schema_only_allows_selected_tools():
    enum = SET.schema(["media"])["properties"]["actions"]["items"]["properties"]["tool"]["enum"]
    assert set(enum) == {"media_control", "play_music"}


def test_no_evidence_falls_back_to_all_tools():
    assert set(SET.tools_for([])) == set(REGISTRY)


def _dir_with(files):
    d = Path(tempfile.mkdtemp())
    for name, body in files.items():
        (d / name).write_text(textwrap.dedent(body))
    return d


def test_unknown_tool_in_skill_file_is_reported():
    d = _dir_with({"a.md": """\
        ---
        name: a
        description: x
        tools: [open_app, does_not_exist]
        triggers: ['open']
        ---
        rules
        """})
    try:
        sk.load(REGISTRY, d); assert False
    except sk.SkillError as e:
        assert "does_not_exist" in str(e)


def test_tool_without_a_skill_is_reported():
    d = _dir_with({"a.md": """\
        ---
        name: a
        description: x
        tools: [open_app]
        triggers: ['open']
        ---
        """})
    try:
        sk.load(REGISTRY, d); assert False
    except sk.SkillError as e:
        assert "belongs to no skill" in str(e)


def test_bad_regex_is_reported():
    d = _dir_with({"a.md": """\
        ---
        name: a
        description: x
        tools: [open_app]
        triggers: ['(unclosed']
        ---
        """})
    try:
        sk.load(REGISTRY, d); assert False
    except sk.SkillError as e:
        assert "bad regex" in str(e)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("pass", n)