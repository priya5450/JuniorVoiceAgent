"""Run: python -m pytest -q test_routing.py   (or: python test_routing.py)
The LLM is stubbed, so these check OUR routing and guards, not the model."""
import json, sys, types
for m in ("mlx_whisper", "sounddevice"):
    try: __import__(m)
    except Exception: sys.modules[m] = types.ModuleType(m)

import guards
import voice_agent as va


class FakeLLM:
    """Stands in for ask_local_llm; records which system prompt was used."""
    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.last_stats = {"prompt_tokens": 1, "output_tokens": 1,
                           "prefill_s": 0.0, "decode_s": 0.0, "load_s": 0.0, "total_s": 0.0}
    def __call__(self, messages, json_mode=False, max_tokens=300, schema=None):
        self.calls.append(messages[0]["content"])
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


def route(cmd, reply):
    fake = FakeLLM(reply)
    original = va.ask_local_llm
    va.ask_local_llm = fake
    try:
        _, plan, tier, selected = va.plan_command(cmd, va.DecisionHarness())
    finally:
        va.ask_local_llm = original
    return plan, tier, selected, fake


def plan_json(tool, **args):
    return {"actions": [{"tool": tool, "arguments": args}], "response": ""}


# ---- chat tier
def test_factual_question_is_answered_directly_without_tools():
    plan, tier, _, fake = route("what is the capital of france", "Paris is the capital of France.")
    assert tier == "chat" and plan["actions"] == [] and "Paris" in plan["response"]
    assert len(fake.calls) == 1 and fake.calls[0] == va.CHAT_PROMPT   # no tool prompt at all

def test_small_talk_is_chat():
    assert route("how are you", "Doing well, thanks!")[1] == "chat"

def test_time_sensitive_question_goes_to_planner_with_web_skill():
    plan, tier, selected, fake = route("what's the latest news on openai",
                                       plan_json("search_and_answer", query="openai news"))
    assert tier == "llm" and "web" in selected and plan["actions"][0]["tool"] == "search_and_answer"
    assert len(fake.calls) == 1 and "search_and_answer" in fake.calls[0]
    assert "set_timer" not in fake.calls[0]                          # other skills not shown

def test_chat_answer_cut_mid_sentence_is_trimmed():
    plan, *_ = route("explain how photosynthesis works",
                     "Plants turn light into sugar. They use chlorophyll and also the")
    assert plan["response"] == "Plants turn light into sugar."


# ---- slot enforcement (the model guessed 10 AM; code must not allow it)
def test_schedule_without_time_or_day_asks_instead_of_guessing():
    plan, tier, *_ = route("schedule a meeting with priya",
                           plan_json("schedule_event", title="Meeting with priya", start="2026-12-15 10:00"))
    assert plan["actions"] == [] and "day and time" in plan["response"]

def test_schedule_with_day_but_no_time_asks_for_time():
    plan, *_ = route("schedule a meeting with priya tomorrow",
                     plan_json("schedule_event", title="Meeting", start="2026-12-15 10:00"))
    assert plan["actions"] == [] and "time" in plan["response"].lower()

def test_schedule_with_day_and_time_passes():
    plan, *_ = route("schedule a design review tomorrow at 3:30 pm",
                     plan_json("schedule_event", title="Design Review", start="2026-12-15 15:30"))
    assert plan["actions"][0]["tool"] == "schedule_event"

def test_update_without_new_time_asks():
    plan, *_ = route("move my design review",
                     plan_json("update_event", title="design review", start="2026-12-15 10:00"))
    assert plan["actions"] == [] and "move it to" in plan["response"]


# ---- multi-step
def test_multi_step_goes_to_planner_not_truncated_fast_route():
    two = {"actions": [{"tool": "open_app", "arguments": {"app_name": "Safari"}},
                       {"tool": "open_folder", "arguments": {"folder_name": "Pictures"}}], "response": ""}
    plan, tier, _, fake = route("open safari and then open my pictures folder", two)
    assert tier == "llm" and len(plan["actions"]) == 2 and len(fake.calls) == 1


# ---- dismissals and confirmation carry-over
def test_no_is_acknowledged_without_any_llm_call():
    plan, tier, _, fake = route("No.", "SHOULD NOT BE CALLED")
    assert tier == "ack" and plan["actions"] == [] and plan["response"] == "" and fake.calls == []

def test_real_commands_are_not_dismissals():
    assert guards.dismissal("no wait open chrome") is None
    assert guards.dismissal("nothing") == "" and guards.dismissal("that's all") == ""

def _confirm_with(reply):
    heard = iter([reply])
    originals = (va.listen, va.speak)
    va.listen = lambda **kw: next(heard)
    va.speak = lambda *a, **k: None
    va.pending["command"] = ""
    try:
        return va.confirm("Should I go ahead?"), va.pending["command"]
    finally:
        va.listen, va.speak = originals
        pend = va.pending["command"]; va.pending["command"] = ""

def test_confirm_no_keeps_the_next_command():
    ok, rest = _confirm_with("No. Increase the brightness.")
    assert ok is False and rest == "Increase the brightness"

def test_confirm_yes_with_filler_keeps_nothing():
    ok, rest = _confirm_with("Yes, go ahead please")
    assert ok is True and rest == ""

def test_confirm_plain_no():
    ok, rest = _confirm_with("No.")
    assert ok is False and rest == ""

def test_confirm_yes_then_extra_command():
    ok, rest = _confirm_with("Yes. Set a timer for ten minutes.")
    assert ok is True and rest == "Set a timer for ten minutes"


# ---- pure guard functions
def test_count_steps():
    assert guards.count_steps("open safari and then open my pictures folder") == 2
    assert guards.count_steps("take a note buy milk and eggs") == 1
    assert guards.count_steps("remind me to call mom and send the report") == 1
    assert guards.count_steps("find the resume pdf and tell me what is in it") == 2

def test_time_and_day_evidence():
    for t in ("at 3 pm", "at nine", "10:30", "in the morning", "noon", "in 20 minutes"):
        assert guards.TIME_RE.search(t), t
    for t in ("tomorrow", "next week", "on friday", "the 5th"):
        assert guards.DAY_RE.search(t), t
    assert not guards.TIME_RE.search("with priya") and not guards.DAY_RE.search("with priya")

def test_trim_to_sentence():
    assert guards.trim_to_sentence("Done.") == "Done."
    assert guards.trim_to_sentence("First sentence here. Second is cut o") == "First sentence here."


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("pass", n)