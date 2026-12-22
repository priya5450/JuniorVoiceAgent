"""Phase 2: skills.

A skill is one markdown file in skills/ - a YAML header plus a body of rules:

    ---
    name: calendar
    description: one line
    risk: read | write | destructive      (documentation for now)
    tools: [get_calendar, ...]            (must exist in the tool registry)
    triggers: [regex, ...]                (any match selects this skill)
    triggers_if_file_selected: [regex]    (extra triggers once a file is chosen)
    examples: [...]                       (used by tests, later by the embedding tier)
    ---
    Markdown body = rules shown to the planner ONLY when this skill is selected.

What skills buy us
------------------
1. Speed + accuracy: the 3B planner sees 3-10 tools instead of ~30, so the
   prompt is much shorter (less prefill) and there are fewer wrong choices.
2. A guard: the old regex router is only allowed to act when the skill that
   owns its tool was also selected. "I need to find my keys" no longer
   becomes a file search.
3. Adding a capability = adding a file, not editing three Python places.

Selection tiers (cheapest first):  triggers  ->  (embeddings, later)  ->  all tools.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import yaml

SKILLS_DIR = Path(__file__).parent / "skills"
VALID_RISK = {"read", "write", "destructive"}


@dataclass
class Skill:
    name: str
    description: str
    tools: List[str]
    triggers: List[re.Pattern]
    file_triggers: List[re.Pattern] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)
    risk: str = "read"
    rules: str = ""


class SkillError(ValueError):
    pass


def _parse(path):
    text = path.read_text(encoding="utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, flags=re.S)
    if not m:
        raise SkillError(f"{path.name}: missing YAML header between --- lines")
    meta = yaml.safe_load(m.group(1)) or {}
    for key in ("name", "description", "tools", "triggers"):
        if not meta.get(key):
            raise SkillError(f"{path.name}: '{key}' is required")
    if meta.get("risk", "read") not in VALID_RISK:
        raise SkillError(f"{path.name}: risk must be one of {sorted(VALID_RISK)}")

    def compile_all(patterns):
        out = []
        for p in patterns or []:
            try:
                out.append(re.compile(p, re.I))
            except re.error as e:
                raise SkillError(f"{path.name}: bad regex {p!r}: {e}") from e
        return out

    return Skill(
        name=meta["name"], description=meta["description"],
        tools=list(meta["tools"]), triggers=compile_all(meta["triggers"]),
        file_triggers=compile_all(meta.get("triggers_if_file_selected")),
        examples=list(meta.get("examples") or []), risk=meta.get("risk", "read"),
        rules=m.group(2).strip(),
    )


class SkillSet:
    def __init__(self, skills: List[Skill], registry: Dict[str, dict]):
        self.skills = {s.name: s for s in skills}
        self.registry = registry
        self.owner: Dict[str, str] = {}
        self._validate()
        self._prompt_cache = {}

    # ---- validation: fail loudly at startup, not mid-conversation ----
    def _validate(self):
        problems = []
        if len(self.skills) == 0:
            problems.append("no skill files found")
        for s in self.skills.values():
            for t in s.tools:
                if t not in self.registry:
                    problems.append(f"skill '{s.name}' lists unknown tool '{t}'")
                elif t in self.owner:
                    problems.append(f"tool '{t}' is in both '{self.owner[t]}' and '{s.name}'")
                else:
                    self.owner[t] = s.name
        for t in self.registry:
            if t not in self.owner:
                problems.append(f"tool '{t}' belongs to no skill (the planner could never use it)")
        if problems:
            raise SkillError("skill setup problems:\n- " + "\n- ".join(problems))

    # ---- selection ----
    def select(self, command, file_selected=False):
        """Names of skills whose triggers match. Empty list = no evidence."""
        t = command.lower().strip()
        hits = []
        for s in self.skills.values():
            pats = list(s.triggers) + (s.file_triggers if file_selected else [])
            if any(p.search(t) for p in pats):
                hits.append(s.name)
        return hits

    def allows(self, plan, selected):
        """Guard for the regex router: every tool in the plan must belong to a
        selected skill. Returns (ok, offending_tool)."""
        for a in (plan or {}).get("actions", []):
            owner = self.owner.get(a.get("tool"))
            if owner is None or owner not in selected:
                return False, a.get("tool")
        return True, None

    def tools_for(self, selected):
        names = selected or list(self.skills)          # no evidence -> everything
        return [t for n in names for t in self.skills[n].tools]

    # ---- prompt + output schema for the planner ----
    def tools_block(self, selected):
        names = selected or list(self.skills)
        blocks, i = [], 1
        for n in names:
            for t in self.skills[n].tools:
                m = self.registry[t]
                args = ", ".join(f'"{k}": "<{v}>"' for k, v in m["args"].items())
                opt = [k for k in m["args"] if k not in m["required"]]
                note = f" (optional: {', '.join(opt)})" if opt else ""
                blocks.append(f"{i}. {t}\n   Purpose: {m['desc']}\n   Arguments: {{{args}}}{note}")
                i += 1
        rules = [f"[{n}]\n{self.skills[n].rules}" for n in names if self.skills[n].rules]
        out = "\n\n".join(blocks)
        if rules:
            out += "\n\nTOOL RULES:\n" + "\n\n".join(rules)
        return out

    def schema(self, selected):
        """JSON schema so the model can only name tools it was given."""
        return {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array", "maxItems": 3,
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "string", "enum": self.tools_for(selected)},
                            "arguments": {"type": "object"},
                        },
                        "required": ["tool", "arguments"],
                    },
                },
                "response": {"type": "string"},
            },
            "required": ["actions"],
        }


def load(registry, directory=SKILLS_DIR) -> SkillSet:
    files = sorted(Path(directory).glob("*.md"))
    return SkillSet([_parse(p) for p in files], registry)
