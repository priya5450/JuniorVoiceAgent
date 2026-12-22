"""Run: python -m pytest -q test_tool_contract.py   (or just: python test_tool_contract.py)"""
import sys, types
for m in ("mlx_whisper", "sounddevice"):
    try: __import__(m)
    except Exception: sys.modules[m] = types.ModuleType(m)

from types import SimpleNamespace
from tool_contract import run_tool, ToolResult, EXCEPTION, SOFT_FAIL, EMPTY


def make_ctx():
    said = []
    return SimpleNamespace(speak=lambda t, *a, **k: said.append(t)), said


def test_success_keeps_speech_flowing():
    ctx, said = make_ctx()
    fn = lambda: ctx.speak("Opening Chrome.")
    r = run_tool("open_app", fn, {}, ctx)
    assert r.ok and r.spoken == ["Opening Chrome."] and said == ["Opening Chrome."]


def test_exception_is_captured():
    ctx, _ = make_ctx()
    def boom(): raise RuntimeError("osascript failed")
    r = run_tool("x", boom, {}, ctx)
    assert not r.ok and r.error == EXCEPTION


def test_spoken_refusal_counts_as_failure():
    ctx, _ = make_ctx()
    r = run_tool("open_app", lambda: ctx.speak("I don't have Foo in my supported application list."), {}, ctx)
    assert not r.ok and r.error == SOFT_FAIL


def test_long_llm_answer_is_not_misread_as_failure():
    ctx, _ = make_ctx()
    long = "The document explains that you can't mix these two. " + "More detail. " * 12
    r = run_tool("ask_documents", lambda: ctx.speak(long), {}, ctx)
    assert r.ok


def test_expect_value():
    ctx, _ = make_ctx()
    r = run_tool("find_file", lambda: None, {}, ctx, expect_value=True)
    assert not r.ok and r.error == EMPTY


def test_migrated_tool_result_is_trusted():
    ctx, _ = make_ctx()
    r = run_tool("t", lambda: ToolResult("t", ok=True, data=42), {}, ctx)
    assert r.ok and r.data == 42


def test_ctx_speak_restored():
    ctx, _ = make_ctx()
    original = ctx.speak
    run_tool("t", lambda: None, {}, ctx)
    assert ctx.speak is original


def test_execute_actions_uses_real_results():
    import voice_agent as va
    said = []
    va.speak = lambda t, block=False: said.append(t)
    va.ctx.speak = va.speak
    va.TOOL_REGISTRY["open_app"] = lambda app_name: va.ctx.speak(f"I don't have {app_name} in my supported application list.")
    h = va.DecisionHarness()
    out = va.execute_actions({"actions": [{"tool": "open_app", "arguments": {"app_name": "foo"}}]}, "open foo", h)
    assert out["success"] is False and out["results"][0].error == SOFT_FAIL
    assert h.last_success is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("pass", name)