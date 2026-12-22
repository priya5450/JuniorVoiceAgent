"""Phase 1: a structured result for every tool call.

Why this exists
---------------
Tools used to speak directly and return None, so the agent could never know
whether an action really worked. A closed loop (verify / retry / ask) needs
that knowledge.

How it works without rewriting 30 tools
---------------------------------------
`run_tool()` wraps any tool call and returns a ToolResult. While the tool
runs it *listens* to what the tool says (speech still goes out immediately,
so latency is unchanged) and catches exceptions. Tools can migrate
gradually: a tool that returns its own ToolResult is trusted as-is.
"""
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, List

# Error kinds the harness can branch on later (retry / ask / give up).
OK = ""
EXCEPTION = "exception"      # the tool crashed
SOFT_FAIL = "soft_fail"      # the tool spoke a refusal / failure sentence
EMPTY = "empty"              # the tool ran but produced nothing useful
BAD_ARGS = "bad_args"        # missing / invalid arguments (set by the executor)

_FAILURE_WORDS = re.compile(
    r"\b(couldn'?t|could not|can'?t|cannot|don'?t know|don'?t have|"
    r"unable|failed|not found|no results?|didn'?t find|nothing found)\b",
    re.I,
)


@dataclass
class ToolResult:
    tool: str
    ok: bool = True
    error: str = OK
    spoken: List[str] = field(default_factory=list)
    data: Any = None
    latency_s: float = 0.0

    def as_log(self):
        status = "ok" if self.ok else f"FAIL({self.error})"
        return f"{self.tool}: {status} in {self.latency_s:.2f}s"


def run_tool(name, fn, arguments, ctx, expect_value=False):
    """Run one tool and always return a ToolResult.

    expect_value: legacy tools such as find_file signal "found nothing" by
    returning a falsy value; set this to treat that as a failure.
    """
    spoken = []
    original_speak = ctx.speak
    caller = threading.get_ident()

    def recording_speak(text, *a, **kw):
        # only record speech from this call's thread (timers speak later,
        # from their own threads, and must not pollute this result)
        if threading.get_ident() == caller:
            spoken.append(str(text))
        return original_speak(text, *a, **kw)

    ctx.speak = recording_speak
    t0 = time.perf_counter()
    try:
        raw = fn(**arguments)
    except Exception as e:                      # noqa: BLE001 - boundary
        return ToolResult(name, ok=False, error=EXCEPTION, spoken=spoken,
                          data=repr(e), latency_s=time.perf_counter() - t0)
    finally:
        ctx.speak = original_speak
    elapsed = time.perf_counter() - t0

    if isinstance(raw, ToolResult):             # migrated tool: trust it
        raw.latency_s = raw.latency_s or elapsed
        raw.spoken = raw.spoken or spoken
        return raw

    if expect_value and not raw:
        return ToolResult(name, ok=False, error=EMPTY, spoken=spoken,
                          data=raw, latency_s=elapsed)

    # transitional heuristic for legacy tools that report failure by speaking
    # (short sentences only: long spoken text is an LLM answer, not a status line)
    if any(len(s) < 100 and _FAILURE_WORDS.search(s) for s in spoken):
        return ToolResult(name, ok=False, error=SOFT_FAIL, spoken=spoken,
                          data=raw, latency_s=elapsed)

    return ToolResult(name, ok=True, spoken=spoken, data=raw, latency_s=elapsed)