"""Phase 0: measure Junior without a microphone.

Feeds written commands through the same routing path as run_agent()
(context resolution -> fast_route -> optional LLM planner -> validate) and
compares the plan to what you expected. Nothing is executed, so it is safe
to run any time.

    python eval_replay.py                 # fast path only (instant, no Ollama)
    python eval_replay.py --llm           # also test cases that need the planner
    python eval_replay.py --llm --repeat 3
    python eval_replay.py --min-accuracy 0.9    # exit 1 if below (CI / pre-commit gate)

Case file: eval/cases.jsonl, one JSON object per line:
    {"say": "set a timer for 10 minutes",
     "expect": [{"tool": "set_timer", "args": {"minutes": "10.0"}}],
     "tier": "fast"}
  tier   "fast" = must be solved by fast_route (no LLM)
         "chat" = a question answered directly, no tools (skipped unless --llm)
         "llm"  = needs the planner (skipped unless --llm)
  expect  list of tools in order; "args" is checked as a subset,
          case-insensitive. Use [] when no tool should run.
  not_fast  true = this sentence must NOT be caught by fast_route (it is a general
          question / chit-chat that a keyword rule would wrongly hijack)
  prior   optional {"tool": ..., "args": {...}} to simulate the previous turn
          (for follow-ups like "delete it").
"""
import argparse
import json
import statistics
import sys
import time
import types
from pathlib import Path


def _stub_missing_modules():
    """Lets the router load on machines without audio / Apple-only packages."""
    for name in ("mlx_whisper", "sounddevice"):
        try:
            __import__(name)
        except Exception:                          # noqa: BLE001
            sys.modules[name] = types.ModuleType(name)
            print(f"[eval] stubbed missing module: {name}")


_stub_missing_modules()
import voice_agent as va                           # noqa: E402


def args_match(expected, actual):
    for k, v in expected.items():
        got = str(actual.get(k, "")).lower().strip()
        if str(v).lower().strip() not in got:
            return False
    return True


def plan_for(case, use_llm):
    """Run one case through the real plan_command(). Nothing is executed."""
    harness = va.DecisionHarness()
    prior = case.get("prior")
    if prior:
        harness.record_action(prior["tool"], prior.get("args", {}), True)
    state = case.get("state", {})
    va.ctx.selected_file = state.get("selected_file", "")
    va.ctx.search_matches = list(state.get("search_matches", []))
    va.ask_local_llm.last_stats = {}
    t0 = time.perf_counter()
    _, plan, tier, selected = va.plan_command(
        case["say"], harness, allow_llm=use_llm and not case.get("not_fast"))
    secs = time.perf_counter() - t0
    va.ctx.selected_file, va.ctx.search_matches = "", []
    return plan, tier, secs, selected, dict(va.ask_local_llm.last_stats)


def check(case, plan):
    expect = case["expect"]
    got = (plan or {}).get("actions", [])
    if len(got) != len(expect):
        return False, f"expected {len(expect)} action(s), got {len(got)}: {got}"
    for e, g in zip(expect, got):
        if e["tool"] != g["tool"]:
            return False, f"expected tool {e['tool']}, got {g['tool']}"
        if not args_match(e.get("args", {}), g["arguments"]):
            return False, f"{e['tool']} args {g['arguments']} lack {e.get('args')}"
    return True, ""


def warm():
    """Load the model once so timings reflect steady state, like run_agent()."""
    print("[eval] warming the model (use --cold to include load time)...")
    t0 = time.perf_counter()
    va.ask_local_llm([{"role": "system", "content": "Reply with JSON."},
                      {"role": "user", "content": "hi"}], json_mode=True, max_tokens=5)
    print(f"[eval] warm-up took {time.perf_counter() - t0:.1f}s")


def pct(values, p):
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="eval/cases.jsonl")
    ap.add_argument("--llm", action="store_true", help="run planner cases too (needs Ollama)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--min-accuracy", type=float, default=0.0)
    ap.add_argument("--prewarm", action="store_true", help="prime every skill prompt first, like startup does")
    ap.add_argument("--cold", action="store_true", help="skip the warm-up call (measures model load too)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    cases = [json.loads(l) for l in Path(a.cases).read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    stats = {t: {"n": 0, "ok": 0, "lat": []} for t in ("fast", "chat", "llm")}
    failures, skipped, llm_stats = [], 0, []
    if a.llm and not a.cold:
        warm()
    if a.llm and a.prewarm:
        va.prewarm_prompts()

    for case in cases:
        want_tier = case.get("tier", "fast")
        if want_tier in ("llm", "chat") and not a.llm:
            skipped += 1
            continue
        for _ in range(a.repeat):
            plan, tier, secs, selected, llm = plan_for(case, a.llm)
            if case.get("not_fast"):                # guard against fast_route hijacking
                ok = tier != "fast"
                why = "" if ok else (f"fast route wrongly handled this: "
                                     f"{[x['tool'] + str(x['arguments']) for x in plan['actions']]}")
                tier = "fast"
            else:
                ok, why = check(case, plan)
                if ok and tier == "chat" and not (plan or {}).get("response"):
                    ok, why = False, "chat tier produced no answer"
                if want_tier == "chat" and tier != "chat":
                    ok, why = False, f"expected the chat tier, got {tier}"
                if want_tier == "fast" and tier != "fast":
                    ok, why = False, "should be solved by fast_route but went to the LLM"
            s = stats[tier]
            s["n"] += 1
            s["ok"] += ok
            if not case.get("not_fast"):
                s["lat"].append(secs)
            if llm:
                llm_stats.append(llm)
            if not ok:
                failures.append((case["say"], why))
            elif a.verbose:
                print(f"  ok   {case['say']!r}  [{tier} {secs*1000:.0f} ms; skills={selected}]")

    print("\n=== results ===")
    total_n = total_ok = 0
    for tier, s in stats.items():
        if not s["n"]:
            continue
        total_n += s["n"]
        total_ok += s["ok"]
        print(f"{tier:5} {s['ok']}/{s['n']} correct ({s['ok']/s['n']:.0%})   "
              f"latency p50={pct(s['lat'],50)*1000:.0f} ms  p95={pct(s['lat'],95)*1000:.0f} ms")
    if llm_stats:
        n = len(llm_stats)
        avg = lambda k: sum(x[k] for x in llm_stats) / n
        hits = sum(1 for x in llm_stats if x["prefill_s"] < 0.5)
        print(f"prompt cache: {hits}/{n} calls reused a cached prompt (prefill < 0.5s)")
        print(f"planner detail over {n} calls: prompt {avg('prompt_tokens'):.0f} tok "
              f"(prefill {avg('prefill_s'):.2f}s) | output {avg('output_tokens'):.0f} tok "
              f"(decode {avg('decode_s'):.2f}s) | model load {max(x['load_s'] for x in llm_stats):.2f}s max")
    if skipped:
        print(f"skipped {skipped} planner cases (run with --llm)")
    if failures:
        print("\n=== failures ===")
        for say, why in dict(failures).items():
            print(f"- {say!r}\n    {why}")
    acc = total_ok / total_n if total_n else 0.0
    print(f"\noverall accuracy: {acc:.0%}")
    sys.exit(0 if acc >= a.min_accuracy else 1)


if __name__ == "__main__":
    main()