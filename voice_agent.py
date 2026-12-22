import datetime
import json
import re
import subprocess

import mlx_whisper
import requests
from scipy.io.wavfile import write
import collections
import queue
import threading
import time
import random
from contextlib import contextmanager

import numpy as np
import ui
from tool_contract import run_tool
import skills as skills_mod
import guards
import vad
import audio
import wake
from session import SessionState, SessionStateMachine
from junior_tools import (
    BASE_TOOLS, TOOLS as NEW_TOOLS, ctx, SITE_ALIASES,
)

OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/chat"

print("Using local Ollama model:", OLLAMA_MODEL)
MODEL = "mlx-community/whisper-small-mlx"

SAMPLE_RATE = 16000

@contextmanager
def timed(label):
    t0 = time.perf_counter()
    yield
    print(f"  [{label}: {time.perf_counter() - t0:.2f}s]")

def clean_for_speech(text):
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_`#>]", "", text)
    return re.sub(r"\s+", " ", text).strip()

speech_q = queue.Queue()

def _tts_worker():
    while True:
        text = speech_q.get()
        try:
            audio.pause()
            ui.set_status("Speaking")
            subprocess.run(
                ["say", "-v", "Daniel", clean_for_speech(text)],
                check=False,
            )
        finally:
            if speech_q.empty():
                time.sleep(0.3)        # let the speaker tail die out before the mic reopens
                audio.resume()
            speech_q.task_done()

threading.Thread(target=_tts_worker, daemon=True).start()

def speak(text, block=False):
    print("Agent:", text)
    ui.add_log(f"Agent: {text}")
    ui.set_status("Speaking")
    speech_q.put(text)
    if block:
        speech_q.join()
def ask_local_llm(messages, json_mode=False, max_tokens=300, schema=None):
    """Chat with Ollama. `schema` (a JSON schema) constrains the output so the
    model can only name tools it was given; falls back to plain JSON mode if
    this Ollama version rejects schemas. Token/time stats go to .last_stats."""
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.1,
            "num_predict": max_tokens,
            "num_ctx": 8192,
        },
    }
    if schema is not None:
        payload["format"] = schema
    elif json_mode:
        payload["format"] = "json"

    response = requests.post(OLLAMA_URL, json=payload, timeout=180)
    if response.status_code == 400 and schema is not None:
        print("  [ollama rejected the schema; using plain JSON mode]")
        payload["format"] = "json"
        response = requests.post(OLLAMA_URL, json=payload, timeout=180)
    response.raise_for_status()

    data = response.json()
    ns = 1e9
    ask_local_llm.last_stats = {
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "prefill_s": data.get("prompt_eval_duration", 0) / ns,
        "decode_s": data.get("eval_duration", 0) / ns,
        "load_s": data.get("load_duration", 0) / ns,
        "total_s": data.get("total_duration", 0) / ns,
    }
    return data["message"]["content"]


ask_local_llm.last_stats = {}

PROMPT_TEMPLATE = """You are the decision-making brain of a local Mac voice assistant.

Your job is to understand the user's intent, decide whether a tool is needed,
and return a valid action plan.

AVAILABLE TOOLS:

%%TOOLS%%

OUTPUT FORMAT:

Return ONLY valid JSON on a single line (no indentation, no line breaks):

{"actions": [{"tool": "tool_name", "arguments": {}}], "response": ""}

"response": when you use tools, leave it as an empty string (the program
speaks the results itself). When no tool is needed, put a short, natural,
spoken answer or question there.

DECISION RULES:

1. Understand what the user actually wants before selecting a tool.
2. Use only the tools listed above. Never invent a tool or argument.
3. If the user asks for multiple operations, include all required actions
   in the correct order (at most 3).
4. Do not add unnecessary actions.
5. If a requested operation is unsupported, explain that in the response
   field. Do not invent alternatives.
6. Keep any response short and natural.
7. Do not claim an action has been completed. The Python program
   executes the actions after receiving your plan.
8. Return valid JSON only, no Markdown or text outside the JSON.
9. Arguments must come from the user's request, never from examples.
10. Use recent conversation context only to resolve pronouns or references
    such as "it", "that", "the first one", or "delete it".
    Never invent missing details.
"""

_prompt_cache = {}


def build_system_prompt(selected=()):
    """Planner prompt containing only the selected skills' tools and rules.
    Identical selections give identical text, so Ollama's prompt cache hits."""
    key = tuple(selected)
    if key not in _prompt_cache:
        _prompt_cache[key] = PROMPT_TEMPLATE.replace(
            "%%TOOLS%%", SKILLS.tools_block(list(key)))
    return _prompt_cache[key]


def understand_command(command, context="", selected=()):
    now = datetime.datetime.now().strftime("%A, %Y-%m-%d %H:%M")
    context_text = f"\nRecent conversation:\n{context}\n" if context else ""
    messages = [
        {"role": "system", "content": build_system_prompt(selected)},
        {"role": "user", "content": (
            f"[Current date and time: {now}]{context_text}\n"
            f"Current user request: {command}"
        )},
    ]
    try:
        result = ask_local_llm(messages, json_mode=True, max_tokens=220,
                               schema=SKILLS.schema(list(selected)))
        st = ask_local_llm.last_stats
        print(f"  [llm: {len(SKILLS.tools_for(list(selected)))} tools, "
              f"in={st['prompt_tokens']} tok/{st['prefill_s']:.2f}s, "
              f"out={st['output_tokens']} tok/{st['decode_s']:.2f}s, "
              f"load={st['load_s']:.2f}s]")
        print("\nRaw LLM output:", result)
        return json.loads(result)
    except Exception as e:
        print("LLM planning failed:", repr(e))
        return None


def _rms(block):
    return float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))

MAX_NOISE_FLOOR = 500
noise_floor = 60.0          # band-limited (300-3400 Hz) level, same units as RMS


def calibrate_noise(seconds=1.2):
    """Measure ambient loudness once at startup (stay quiet for a second)."""
    global noise_floor
    audio.start()
    audio.flush()
    for _ in range(7):                       # drop the stream opening transient
        audio.read()
    levels = [vad.band_level(audio.read()) for _ in range(int(seconds / 0.03))]
    noise_floor = min(float(np.percentile(levels, 20)), MAX_NOISE_FLOOR)
    print(f"Ambient noise level: {noise_floor:.0f}")


def record_until_silence(max_s=15, silence_ms=900, wait_s=6,
                         sensitivity=1.0, min_speech_ms=240):
    """Record one utterance. The Endpointer (vad.py) decides when you stopped;
    the trace line printed at the end says exactly why it stopped and how long
    you waited after your last word."""
    global noise_floor
    block = int(SAMPLE_RATE * 0.03)
    ep = vad.Endpointer(noise_floor, silence_ms=silence_ms, sensitivity=sensitivity,
                        wait_s=wait_s, max_s=max_s, min_speech_ms=min_speech_ms)
    blocks = []
    audio.start()
    empty_reads = 0
    while True:
        try:
            data = audio.read(timeout=0.5)
            empty_reads = 0
        except queue.Empty:
            empty_reads += 1
            if empty_reads >= 20:
                ep.reason = "no_speech"
                print("  " + ep.trace())
                return None
            continue
        level = vad.band_level(data)
        blocks.append(data)
        if not ep.started and level <= ep.start_thr:
            noise_floor = min(0.95 * noise_floor + 0.05 * level, MAX_NOISE_FLOOR)
        if ep.update(level) == "stop":
            break

    print("  " + ep.trace())
    if not ep.result().heard_speech:
        return None
    first = max(0, ep.start_i - 1 - 14)                       # ~400 ms before speech
    last = ep.last_loud_i + 8                                 # ~240 ms after the last word
    return np.concatenate(blocks[first:last]).flatten().astype(np.float32) / 32768.0

_JUNK = {"you", "bye", "unknown", "unintelligible", "thank you", "thanks",
         "thanks for watching", "thank you for watching", "[blank_audio]", "blank audio"}
def _looks_like_hallucination(text):
    t = text.lower().strip(" .!?,")
    if t in _JUNK:
        return True
    words = re.findall(r"[a-z']+", t)
    return len(words) >= 6 and len(set(words)) / len(words) < 0.4

DEFAULT_PROMPT = (
    "Voice commands for a computer assistant. Examples: Remind me to send the report "
    "today at 5 PM. Schedule a design review tomorrow at 3:30 PM. What's on my calendar? "
    "Set a timer for 10 minutes. Turn the volume up. Increase the brightness. "
    "What's on my screen? Give me my morning briefing. Open Chrome. "
    "Find a resume PDF. Search for a resume video. Summarize a document."
)
CONFIRM_PROMPT = "Yes. No. Yes, go ahead. Yes please. Cancel. No, don't."

def listen(sensitivity=1.0, wait_s=6, prompt=None, max_s=20, silence_ms=900):
    print("\nListening...")
    with timed("record"):
        audio = record_until_silence(max_s=max_s, silence_ms=silence_ms,
                                     sensitivity=sensitivity, wait_s=wait_s)
    if audio is None:
        return ""

    print(f"  [audio: {len(audio) / SAMPLE_RATE:.1f}s]")
    with timed("stt"):
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=MODEL,
            language="en",
            initial_prompt= prompt or DEFAULT_PROMPT,
            condition_on_previous_text=False,
            temperature=0.0,      # one decode pass; the default retries up to 6x on poor audio
        )

    command = result["text"].strip()
    print("You said:", command)
    ui.add_log(f"You said: {command}")
    if _looks_like_hallucination(command):
        print("  [ignored: looks like a Whisper hallucination]")
        return ""
    return command

TOOL_REGISTRY = {}
REQUIRED_ARGUMENTS = {}
ALLOWED_ARGUMENTS = {}
TRANSCRIPT_ARG = {}      # tools whose question is always the raw transcript

pending = {"command": ""}      # text heard during a confirmation that was really the NEXT command
_NO_RE = re.compile(r"\b(no|nope|cancel|don't|stop)\b", re.I)
_YES_RE = re.compile(r"\b(yes|yeah|yep|yup|sure|ok|okay|confirm|go ahead|do it)\b", re.I)
_FILLER_RE = re.compile(r"\b(go ahead|please|do it|sure|yes|yeah|yep|yup|ok|okay|thanks|thank you|"
                        r"confirm|no|nope|cancel|that|it)\b", re.I)


def confirm(question):
    """Ask a yes/no question. If the reply carries more than the answer
    ("No. Increase the brightness."), keep the rest for the next turn instead of
    throwing it away."""
    speak(question, block=True)
    for attempt in range(3):
        raw = listen(sensitivity=0.6, wait_s=8, prompt=CONFIRM_PROMPT,
                     silence_ms=700, max_s=8)
        hits = [m for m in (_NO_RE.search(raw), _YES_RE.search(raw)) if m]
        if hits:
            first = min(hits, key=lambda m: m.start())
            rest = raw[first.end():].strip(" ,.!?")
            if len(re.findall(r"[A-Za-z']+", _FILLER_RE.sub("", rest))) >= 2:
                pending["command"] = rest
                print(f"  [kept for next turn: {rest!r}]")
            return not _NO_RE.fullmatch(first.group(0))        # 'no' -> False, 'yes' -> True
        if attempt < 2:
            speak("Please say yes or no.", block=True)
    return False


# plug the new tools in
ctx.speak = speak
ctx.llm = ask_local_llm
ctx.confirm = confirm
ctx.dictate = lambda: listen(wait_s=8, max_s=60, silence_ms=1800,
                             prompt="A personal note, dictated aloud.")

for _tools in (BASE_TOOLS, NEW_TOOLS):
    for _name, _meta in _tools.items():
        TOOL_REGISTRY[_name] = _meta["fn"]
        REQUIRED_ARGUMENTS[_name] = set(_meta["required"])
        ALLOWED_ARGUMENTS[_name] = set(_meta["args"])
        if _meta.get("transcript_arg"):
            TRANSCRIPT_ARG[_name] = _meta["transcript_arg"]


SKILLS = skills_mod.load({**BASE_TOOLS, **NEW_TOOLS})
print(f"Loaded {len(SKILLS.skills)} skills covering {len(SKILLS.owner)} tools")


def _overlap(a, b):
    wa = set(re.findall(r"\w+", a.lower()))
    wb = set(re.findall(r"\w+", b.lower()))
    return len(wa & wb) / max(len(wa), 1) >= 0.5


def _fix_routing(tool_name, arguments, user_command):
    if tool_name == "add_note":
        return tool_name, {"text": _note_body(arguments.get("text", ""))}
    if tool_name == "find_file":
        arguments = dict(arguments)
        folder = arguments.get("folder", "").lower()
        if (folder == "documents" and "document" not in user_command.lower()
                or folder == "knowledge" and "knowledge" not in user_command.lower()):
            arguments.pop("folder", None)
        ordinal = re.search(
            r"\b(first|second|third|1st|2nd|3rd)\b",
            user_command,
            flags=re.I,
        )
        query = arguments.get("query", "")
        if ordinal and ordinal.group(1).lower() not in query.lower():
            arguments["query"] = f"{ordinal.group(1)} {query}".strip()
    if tool_name == "update_note":
        text = arguments.get("text", "")
        if not text:
            m = re.search(
                r"\bupdate\s+(?:my\s+)?note(?:\s+(?:called|named))?\s+(.+?)\s+(?:to|with)\s+(.+)",
                user_command, flags=re.I)
            if m:
                return tool_name, {"title": m.group(1).strip(), "text": m.group(2).strip()}
    if tool_name == "update_reminder":
        arguments = dict(arguments)
        if not arguments.get("title"):
            arguments["title"] = ""
        if arguments.get("text", "").lower().strip() in {
                "update reminder text", "update reminder text or time"}:
            arguments.pop("text", None)
    """Deterministic safety net for confusions a small planner makes."""
    if tool_name == "schedule_event" and re.search(r"\b(re)?mind me\b", user_command.lower()):
        return "add_reminder", {
            "text": arguments.get("title") or user_command,
            "when": arguments.get("start", ""),
        }
    return tool_name, arguments
def _act(tool, **args):
    print(f"  [fast route: {tool}]")
    return {"actions": [{"tool": tool, "arguments": args}], "response": ""}


_UP = r"\b(up|increase|raise|louder|higher|more|boost)\b"
_DOWN = r"\b(down|decrease|lower|reduce|quieter|softer|less|dim)\b"


def _strip_when(text):
    text = re.sub(r"\b(today|tomorrow|tonight|this (morning|afternoon|evening))\b", "", text)
    text = re.sub(r"\b(at|by)\s+\d{1,2}([:.]\d{2})?\s*(a\.?m\.?|p\.?m\.?)?", "", text)
    text = re.sub(r"\bin\s+(\d+|an?)\s+(minute|min|hour|hr)s?\b", "", text)
    return re.sub(r"\s+", " ", text).strip(" .,")

_SITES = "|".join(sorted((re.escape(s) for s in SITE_ALIASES), key=len, reverse=True))
_SEARCH_V = r"(?:search(?:\s+for)?|look\s+up|look\s+for|find)"


def _site_search_plan(t):
    """'open youtube and search for X' / 'search X on youtube' -> (site, query)."""
    for pat, site_i, query_i in (
        (rf"\b(?:open|go to|launch|start)\s+({_SITES})\s*(?:,|and|then)?\s*{_SEARCH_V}\s+(.+)", 1, 2),
        (rf"\b{_SEARCH_V}\s+({_SITES})\s+for\s+(.+)", 1, 2),
        (rf"\b{_SEARCH_V}\s+(.+?)\s+(?:on|in|at|using)\s+({_SITES})\b", 2, 1),
        (rf"\b({_SITES})\s+search\s+(?:for\s+)?(.+)", 1, 2),
    ):
        m = re.search(pat, t)
        if m:
            query = re.sub(r"\s*\bplease$", "", m.group(query_i)).strip()
            if query:
                return m.group(site_i), query
    return None


def _note_body(rest):
    """Strip instruction words so only the note content is left."""
    rest = (rest or "").strip()
    while True:
        new = re.sub(r"^[\s:,.\-]+", "", rest)
        new = re.sub(r"^(this down|down|of|about|saying|that|to|please)(?![\w'])", "", new, flags=re.I)
        new = re.sub(r"^for\s+me(?![\w'])", "", new, flags=re.I)
        new = re.sub(r"^\s*(whatever|what)\s+(i\s+am|i'm|i)\s+(saying|say|speaking|speak)(?![\w'])",
                     "", new, flags=re.I)
        new = new.strip()
        if new == rest:
            break
        rest = new
        rest = rest.strip(" :,.-?!")
    return rest if re.search(r"\w", rest) else ""    # punctuation only = no text

def fast_route(command):
    """Deterministic routing for predictable commands. Returns a plan or None."""
    t = command.lower().strip(" .!?")
    if not t:
        return None
    plan = _site_search_plan(t)
    if plan:
        return _act("site_search", site=plan[0], query=plan[1])

    app_names = (
        "google chrome", "vs code", "chrome", "safari", "finder",
        "vscode", "calculator", "terminal", "notes", "music", "textedit",
    )
    app_pattern = "|".join(re.escape(name) for name in app_names)
    m = re.search(
        rf"\b(?:open|launch|start)\s+(?:the\s+)?({app_pattern})\b",
        t,
    )
    if m:
        return _act("open_app", app_name=m.group(1))

    if re.fullmatch(
            r"(?:summarize|tell me about|what is in)\s+(?:it|that|this)",
            t):
        return _act("ask_documents", question=command)

    if re.fullmatch(
            r"(?:use|select|choose)\s+(?:the\s+)?"
            r"(first|second|third|1st|2nd|3rd)\s+(?:one|file)",
            t):
        ordinal = re.search(r"(first|second|third|1st|2nd|3rd)", t).group(1)
        return _act("ask_documents", question=command, path=ordinal)

    m = re.search(
        r"\b(?:find|search for|locate)\s+(?:a\s+|the\s+)?(.+?)"
        r"\s+and\s+(?:tell me what is (?:in|inside)|what is (?:in|inside)|"
        r"summarize|describe)\b",
        t,
    )
    if m:
        query = m.group(1).strip()
        extension = ""
        ext_match = re.search(r"\b(pdf|text|markdown)\b", query)
        if ext_match:
            extension = {"text": "txt", "markdown": "md"}.get(
                ext_match.group(1), ext_match.group(1)
            )
            query = re.sub(r"\b(pdf|text|markdown)\b", "", query).strip()
        query = re.sub(r"\.(pdf|txt|md)\b", "", query).strip()
        query = re.sub(r"[.,!?]+$", "", query).strip()
        if query:
            find_args = {"query": query}
            if extension:
                find_args["extension"] = extension
            return {
                "actions": [
                    {"tool": "find_file", "arguments": find_args},
                    {"tool": "ask_documents", "arguments": {"question": command}},
                ],
                "response": "",
            }

    m = re.search(
        r"\b(?:what(?:'s| is) in|tell me about|summarize)\s+(?:the\s+)?(.+)",
        t,
    )
    if m:
        query = m.group(1).strip()
        extension = ""
        ext_match = re.search(r"\b(pdf|text|markdown)\b", query)
        if ext_match:
            extension = {"text": "txt", "markdown": "md"}.get(
                ext_match.group(1), ext_match.group(1)
            )
            query = re.sub(r"\b(pdf|text|markdown)\b", "", query).strip()
        query = re.sub(r"\.(pdf|txt|md)\b", "", query).strip()
        query = re.sub(r"[.,!?]+$", "", query).strip()
        if query:
            find_args = {"query": query}
            if extension:
                find_args["extension"] = extension
            return {
                "actions": [
                    {"tool": "find_file", "arguments": find_args},
                    {"tool": "ask_documents", "arguments": {"question": command}},
                ],
                "response": "",
            }

    m = re.search(
        r"\b(?:find|search for|locate)\s+(?:a\s+|the\s+)?(?:file\s+)?"
        r"(.+?)(?:[!?]|[.](?=\s|$)|$)",
        t,
    )
    if m:
        query = m.group(1).strip()
        folder = ""
        folder_match = re.search(
            r"\s+(?:in|inside)\s+(documents|downloads|desktop|knowledge)\b",
            query,
        )
        if folder_match:
            folder = folder_match.group(1)
            query = query[:folder_match.start()].strip()
        extension = ""
        ext_match = re.search(r"\b(pdf|text|markdown)\s*$", query)
        if ext_match:
            extension = {"text": "txt", "markdown": "md"}.get(
                ext_match.group(1), ext_match.group(1)
            )
            query = query[:ext_match.start()].strip()
        else:
            ext_match = re.search(r"^(pdf|text|markdown)\s+", query)
            if ext_match:
                extension = {"text": "txt", "markdown": "md"}.get(
                    ext_match.group(1), ext_match.group(1)
                )
                query = query[ext_match.end():].strip()
        if query:
            return _act("find_file", query=query, **({"folder": folder} if folder else {}),
                        **({"extension": extension} if extension else {}))

    if (re.search(r"\b(delete|remove|cancel)\b", t)
            and re.search(r"\b(meeting|event|appointment)\b", t)):
        title = ""
        m = re.search(r"\b(?:with|called|named)\s+(.+?)(?:\s+(?:at|on|today|tomorrow)\b|$)", t)
        if m:
            title = m.group(1).strip()
        return _act("delete_event", title=title)

    if (re.search(r"\b(update|change|move|reschedule)\b", t)
            and re.search(r"\b(meeting|event|appointment)\b", t)):
        return _act("update_event", title="meeting")

    if re.search(r"\b(delete|remove|cancel)\b.*\b(reminder)\b", t):
        m = re.search(r"\b(?:delete|remove|cancel)\b\s+(?:that|the|my)?\s*reminder\s*(?:to|about)?\s*(.+)", t)
        return _act("delete_reminder", title=(m.group(1).strip() if m else "reminder"))

    if re.search(r"\b(delete|remove)\b.*\b(note)\b", t):
        m = re.search(r"\b(?:delete|remove)\b\s+(?:that|the|my)?\s*note\s*(?:called|named)?\s*(.+)", t)
        return _act("delete_note", title=(m.group(1).strip() if m else "note"))
    
    m = re.search(r"\b(?:re)?mind me\s+(?:to |about |that )?(.+)", t)     # also catches "mind me"
    if m:
        text = _strip_when(m.group(1))
        if text:
            return _act("add_reminder", text=text)

    m = re.search(r"\b(?:take|make|add|save|write|create)\s+(?:down\s+)?(?:a\s+|the\s+)?(?:quick\s+)?note\b(.*)",
                  command, flags=re.I | re.S)
    if m:
        body = _note_body(m.group(1))
        return _act("add_note", **({"text": body} if body else {}))

    if re.search(r"\bbattery\b", t):
        return _act("get_battery")

    if re.search(r"\bbrightness\b", t):
        if re.search(_UP, t):
            return _act("system_brightness", action="up")
        if re.search(_DOWN, t):
            return _act("system_brightness", action="down")

    if re.search(r"\b(volume|sound|louder|quieter|mute|unmute)\b", t):
        if re.search(r"\bunmute\b", t):
            return _act("system_volume", action="unmute")
        if re.search(r"\bmute\b", t):
            return _act("system_volume", action="mute")
        m = re.search(r"\b(\d{1,3})\s*(%|percent)", t) or re.search(r"\bto\s+(\d{1,3})\b", t)
        if m:
            return _act("system_volume", action="set", level=m.group(1))
        if re.search(_UP, t):
            return _act("system_volume", action="up")
        if re.search(_DOWN, t):
            return _act("system_volume", action="down")

    if re.search(r"\b(pause|resume)\b", t) and not re.search(r"\b(video|youtube|download)\b", t):
        return _act("media_control", action="pause" if "pause" in t else "play")
    m = re.search(r"\b(?:play|open)\b.+\b(?:song|track)\b\s+(.+)", t)
    if m:
        return _act("play_music", query=m.group(1))
    if re.fullmatch(r"(?:play|start)\s+(?:some\s+)?music", t):
        return _act("media_control", action="play")
    m = re.search(r"\b(?:play|open)\b\s+(?:music\s+(?:and\s+)?(?:play\s+)?)?(.+)", t)
    if m and re.search(r"\b(music|apple music)\b", t):
        return _act("play_music", query=m.group(1))
    m = re.search(r"\bplay\s+(.+)", t)
    if m and not re.search(r"\b(video|youtube|music)\b", t):
        return _act("play_music", query=m.group(1))
    if re.search(r"\bstop\b.*\b(music|song|track)\b", t):
        return _act("media_control", action="pause")
    if re.search(r"\b(skip|next (song|track))\b", t):
        return _act("media_control", action="next")
    if re.search(r"\b(previous|last) (song|track)\b|\bgo back a (song|track)\b", t):
        return _act("media_control", action="previous")
    if re.search(r"\b(play|start)\b.*\b(music|songs?|track)\b", t):
        return _act("media_control", action="play")
    if re.search(r"what('?s| is) (this song|playing)|now playing|what song", t):
        return _act("media_control", action="now_playing")

    if re.search(r"\btimer\b", t):
        m = re.search(r"(\d+(?:\.\d+)?)\s*(second|sec|minute|min|hour|hr)s?\b", t)
        if m:
            n, unit = float(m.group(1)), m.group(2)
            minutes = n / 60 if unit.startswith("sec") else n * 60 if unit in ("hour", "hr") else n
            return _act("set_timer", minutes=str(minutes))

    if re.search(r"\b(weather|forecast)\b", t):
        m = re.search(r"\b(?:in|for)\s+([a-z][a-z ]+?)(?:\s+(?:today|tomorrow|now|right now))?$", t)
        return _act("get_weather", city=m.group(1) if m else "")

    if re.search(r"\b(morning briefing|daily briefing|brief me|my briefing|what('?s| is) my day|what does my day look like)\b", t):
        return _act("morning_briefing")

    if re.search(r"what('?s| is) the (time|date)\b|\bwhat time is it\b|\btell me the time\b|today'?s date", t):
        return _act("tell_time")

    if re.search(r"\bscreenshot\b", t):
        return _act("take_screenshot")
    if re.search(r"\b(on|of) (my|the) screen\b|\bwhat am i looking at\b|\b(look at|describe) (my|the) screen\b", t):
        return _act("describe_screen", question=command)

    reads = re.search(r"\b(what|what's|show|read|tell|check|any|do i have|upcoming|am i (free|busy))\b", t)
    creates = re.match(r"^(please |can you |could you )?(schedule|book|create|add|set up|put)\b", t)
    if reads and not creates and re.search(r"\b(calendar|agenda|meetings?|events?|schedule)\b", t):
        days = 7
        if re.search(r"\b(today|tomorrow)\b", t):
            days = 1
        elif re.search(r"\bmonth\b", t):
            days = 30
        else:
            m = re.search(r"(\d+)\s*days?", t)
            if m:
                days = int(m.group(1))
        return _act("get_calendar", days=str(days))

    return None

CHAT_PROMPT = (
    "You are Junior, a friendly voice assistant on a Mac. Answer in one or two "
    "short spoken sentences. Plain text only: no lists, markdown or emojis. If "
    "you are not sure, or the answer depends on current information, say so "
    "briefly and offer to search the web."
)


def answer_directly(command, context=""):
    """One small LLM call with no tools: for questions and small talk.
    The prompt is ~60 tokens, so prefill is negligible and it never opens
    Chrome or runs a web search for 'what is the capital of France'."""
    user = (f"Recent conversation:\n{context}\n\n" if context else "") + command
    try:
        text = ask_local_llm(
            [{"role": "system", "content": CHAT_PROMPT},
             {"role": "user", "content": user}],
            max_tokens=90,
        )
        st = ask_local_llm.last_stats
        print(f"  [chat: in={st['prompt_tokens']} tok/{st['prefill_s']:.2f}s, "
              f"out={st['output_tokens']} tok/{st['decode_s']:.2f}s]")
        return guards.trim_to_sentence(text) or "Sorry, I don't have an answer to that."
    except Exception as e:
        print("Chat answer failed:", repr(e))
        return "Sorry, I couldn't think of an answer to that."


def plan_command(command, harness, allow_llm=True):
    """Everything between 'heard' and 'execute'. run_agent() and the replay
    tests both call this, so what we test is what runs.

    Tiers, cheapest first:
      ack     - "no", "that's all": acknowledged without running anything
      replay  - "again" style repeats of the previous action
      fast    - regex router (guarded by skills and a multi-step check)
      chat    - a question/small talk that no tool skill claimed: answer directly
      llm     - the tool planner, shown only the matching skills' tools
    Returns (resolved_command, plan, tier, selected_skills)."""
    resolved = harness.resolve_contextual_command(command)
    plan = harness.resolve_contextual_plan(command)
    file_selected = bool(ctx.selected_file or ctx.search_matches)
    selected = SKILLS.select(resolved, file_selected=file_selected)
    tier = "replay"
    if plan is None and guards.dismissal(resolved) is not None:
        return resolved, {"actions": [], "response": guards.dismissal(resolved)}, "ack", selected
    if plan is None:
        plan = fast_route(resolved)
        tier = "fast"
        if plan is not None:
            ok, bad = SKILLS.allows(plan, selected)
            if not ok:
                print(f"  [guard: fast route's '{bad}' vetoed, no matching skill]")
                plan = None
            elif guards.drops_steps(resolved, plan):
                print("  [guard: fast route would drop part of a multi-step command]")
                plan = None
        if plan is None:
            if guards.looks_like_chat(resolved, selected):
                tier = "chat"
                if allow_llm:
                    plan = {"actions": [],
                            "response": answer_directly(resolved, harness.context_for_prompt())}
            else:
                tier = "llm"
                if allow_llm:
                    plan = understand_command(resolved, harness.context_for_prompt(), selected)
                    plan = guards.enforce_slots(resolved, plan)
    return resolved, harness.validate_plan(plan), tier, selected


class DecisionHarness:
    def __init__(self, history_limit=4):
        self.history = collections.deque(maxlen=history_limit)
        self.last_tool = ""
        self.last_args = {}
        self.last_success = True
        self.last_plan = None

    def context_for_prompt(self):
        lines = []
        for turn in self.history:
            lines.append(f"User: {turn['command']}")
            if turn.get("response"):
                lines.append(f"Assistant: {turn['response']}")
            if turn.get("tool"):
                lines.append(f"Last tool: {turn['tool']}")
        return "\n".join(lines)[-900:]

    def resolve_contextual_command(self, command):
        t = command.lower().strip(" .!?")
        pronoun = re.search(r"\b(it|that|this)\b", t)
        if not pronoun:
            return command

        args = self.last_args
        if re.search(r"\b(delete|remove|cancel)\b", t):
            if self.last_tool == "schedule_event":
                title = args.get("title", "")
                if title:
                    return f"delete meeting with {title}"
            if self.last_tool == "add_reminder":
                text = args.get("text", "")
                if text:
                    return f"delete reminder {text}"
            if self.last_tool == "add_note":
                text = args.get("text", "")
                if text:
                    return f"delete note {text}"

        if re.search(r"\b(update|change|move|reschedule)\b", t):
            if self.last_tool == "schedule_event":
                title = args.get("title", "")
                if title:
                    return f"{command} meeting with {title}"

        return command

    def resolve_contextual_plan(self, command):
        if (self.last_success and self.last_plan
                and re.search(r"\b(again|repeat)\b", command, flags=re.I)):
            return self.last_plan
        return None

    def validate_plan(self, result):
        if not isinstance(result, dict):
            return None
        actions = result.get("actions")
        if not isinstance(actions, list):
            return {"actions": [], "response": result.get("response", "")}

        cleaned = []
        for action in actions[:3]:
            if not isinstance(action, dict):
                continue
            tool_name = action.get("tool")
            arguments = action.get("arguments") or {}
            if tool_name not in TOOL_REGISTRY or not isinstance(arguments, dict):
                continue
            allowed = ALLOWED_ARGUMENTS[tool_name]
            arguments = {
                key: value for key, value in arguments.items()
                if key in allowed
            }
            cleaned.append({"tool": tool_name, "arguments": arguments})

        return {
            "actions": cleaned,
            "response": result.get("response", ""),
        }

    def record_action(self, tool_name, arguments, success):
        self.last_tool = tool_name
        self.last_args = dict(arguments)
        self.last_success = success

    def record_turn(self, command, result, execution_status):
        response = result.get("response", "") if isinstance(result, dict) else ""
        self.last_plan = result
        self.last_success = execution_status.get("success", False)
        self.history.append({
            "command": command,
            "response": response,
            "tool": self.last_tool,
            "success": execution_status.get("success", False),
        })


def execute_actions(result, user_command, harness=None):
    if not isinstance(result, dict):
        speak("I couldn't understand that request.")
        return {"success": False, "failed_tools": []}

    actions = result.get("actions")
    if not isinstance(actions, list) or not actions:
        speak(result.get("response") or "I couldn't understand that request.")
        return {"success": bool(result.get("response")), "failed_tools": []}
    
    deduped = []
    for a in actions:
        if not deduped or a != deduped[-1]:
            deduped.append(a)
    actions = deduped[:3]
   
    failed_tools = []
    results = []
    find_file_failed = False
    for action in actions:
        if not isinstance(action, dict):
            speak("Invalid action received.")
            failed_tools.append("invalid_action")
            continue
        tool_name = action.get("tool")
        
        arguments = action.get("arguments") or {}
        if not isinstance(arguments, dict):
            speak("Invalid tool arguments.")
            failed_tools.append("invalid_arguments")
            continue

        if tool_name == "respond":
            speak(str(arguments.get("message", "")))
            continue

        if tool_name == "ask_documents" and find_file_failed:
            continue

        if tool_name not in TOOL_REGISTRY:
            speak("I don't have permission to perform that action.")
            failed_tools.append(tool_name)
            continue
       
        tool_name, arguments = _fix_routing(tool_name, arguments, user_command)
        ctx.user_command = user_command
       
        # keep only known arguments, as strings (small planners invent extra keys)
        allowed = ALLOWED_ARGUMENTS[tool_name]
        arguments = {k: str(v).strip() for k, v in arguments.items()
                     if k in allowed and v is not None and str(v).strip()}

        if tool_name == "search_and_answer" and not _overlap(arguments.get("query", ""), user_command):
            arguments["query"] = user_command
       
        if tool_name in TRANSCRIPT_ARG:
            key = TRANSCRIPT_ARG[tool_name]
            if not _overlap(arguments.get(key, ""), user_command):
                arguments[key] = user_command

        if not REQUIRED_ARGUMENTS[tool_name] <= set(arguments):
            speak("I didn't catch all the details for that. Could you say it again?")
            failed_tools.append(tool_name)
            if harness:
                harness.record_action(tool_name, arguments, False)
            if tool_name == "find_file":
                find_file_failed = True
            continue

        print(f"Executing: {tool_name} {arguments}")
        res = run_tool(tool_name, TOOL_REGISTRY[tool_name], arguments, ctx,
                       expect_value=(tool_name == "find_file"))
        results.append(res)
        print(f"  [{res.as_log()}]")
        if not res.ok:
            failed_tools.append(tool_name)
            if res.error == "exception":
                print("Tool execution failed:", res.data)
                speak(f"I couldn't complete {tool_name.replace('_', ' ')}.")
            if tool_name == "find_file":
                find_file_failed = True
        if harness:
            harness.record_action(tool_name, arguments, res.ok)

    return {
        "success": not failed_tools,
        "failed_tools": failed_tools,
        "results": results,
    }



def warm_up():
    print("Warming up models...")
    with timed("whisper warm-up"):
        mlx_whisper.transcribe(
            np.zeros(SAMPLE_RATE, dtype=np.float32),
            path_or_hf_repo=MODEL,
            language="en",
        )
    with timed("ollama warm-up"):
        ask_local_llm(
            [{"role": "system", "content": build_system_prompt(())},
             {"role": "user", "content": "hello"}],
            json_mode=True, max_tokens=20,
        )
    calibrate_noise()
    threading.Thread(target=prewarm_prompts, daemon=True).start()


def prewarm_prompts():
    """Ollama only pays full prefill the FIRST time it sees a prompt (about
    2.5s for a skill prompt, 8s for the all-tools one, measured on this Mac);
    afterwards it reuses the cache (~0.1s). So read every skill prompt once,
    in the background, right after startup."""
    t0 = time.perf_counter()
    prompts = [CHAT_PROMPT] + [build_system_prompt((n,)) for n in SKILLS.skills]
    prompts.append(build_system_prompt(()))
    for system in prompts:
        try:
            ask_local_llm([{"role": "system", "content": system},
                           {"role": "user", "content": "hi"}], max_tokens=1)
        except Exception as e:
            print("prewarm failed:", repr(e))
            return
    print(f"  [prompt cache primed: {len(prompts)} prompts in {time.perf_counter() - t0:.1f}s]")

GREETINGS = ["Hi, how can I help?", "Yes, I'm listening.", "Hello! What can I do for you?"]

_WAKE_PHRASE_RE = re.compile(
    r"^\W*(?:(?:hey|hi|hello|ok|okay)\W+)?(?:jarvis|jervis|jarvas|junior)\b[\s,.!:;-]*", re.I)


def strip_wake_phrase(text):
    """'Hey Jarvis, open Google' -> 'open Google';  'Hey Jarvis' -> ''."""
    return _WAKE_PHRASE_RE.sub("", text or "", count=1).strip()

def run_agent():
    harness = DecisionHarness()
    ui.set_status("Getting ready...")
    warm_up()
    try:
        detector = wake.WakeDetector()
    except Exception as exc:
        ui.set_status("Wake detector unavailable")
        print(exc)
        return

    state = SessionStateMachine()
    ui.set_status("Standby")

    def beep(sound):
        audio.pause()
        subprocess.run(["afplay", sound], check=False)
        audio.resume()

    def process_command(command):
        """Run one user turn and report whether it produced a follow-up."""
        if len(command) < 3:
            return False
        normalized = command.lower().strip(" .!?")
        if normalized in {"quit", "exit"}:
            speak("Goodbye.", block=True)
            ui.shutdown_requested.set()
            return False
        if normalized in {"stop", "goodbye", "that's all"}:
            speak("Okay.", block=True)
            state.standby()
            return False

        state.command_received()
        ui.set_status("Thinking")
        with timed("plan"):
            resolved_command, result, tier, selected = plan_command(command, harness)
            print(f"  [route: {tier}; skills: {selected or 'none matched'}]")
        if tier == "ack":
            if result and result.get("response"):
                speak(result["response"], block=True)
            state.response_finished(follow_up=False)
            return False
        with timed("execute"):
            execution_status = execute_actions(result, resolved_command, harness)
        harness.record_turn(command, result, execution_status)
        state.response_finished(follow_up=True)
        return True

    def go_standby(play_beep=True):
        state.standby()
        if play_beep:
            beep("/System/Library/Sounds/Purr.aiff")
        detector.reset()                  # forget the last "Hey Jarvis"
        print("[session: -> STANDBY]")
    
    fresh_wake = False
    wake_chunks = []
    while not ui.shutdown_requested.is_set():
        try:
            # ---- STANDBY: only the wake-word model hears the mic
            if state.state == SessionState.STANDBY:
                ui.set_status("Standby")
                try:
                    wake_chunks.append(audio.read(timeout=0.5))
                except queue.Empty:
                    continue
                wake_samples = np.concatenate(wake_chunks)
                while len(wake_samples) >= 1280:
                    chunk = wake_samples[:1280]
                    wake_samples = wake_samples[1280:]
                    if detector.detect(chunk, time.monotonic()):
                        wake_samples = np.zeros(0, dtype=np.int16)
                        state.wake()
                        fresh_wake = True
                        ui.set_status("Listening")
                        print("[session: STANDBY -> ACTIVE]")
                        break
                wake_chunks = [wake_samples] if len(wake_samples) else []
                continue

            # ---- ACTIVE / FOLLOW_UP
            if pending["command"]:            # said during a confirmation: handle it FIRST
                command, pending["command"] = pending["command"], ""
                print(f"Carried over: {command}")
            else:
                ui.set_status("Listening")
                if fresh_wake:
                    fresh_wake = False
                    # 1) command in the same breath? ("Hey Jarvis, open Google")
                    command = strip_wake_phrase(listen(wait_s=1.2))
                    if not command:
                        # 2) only the wake word was said: greet, then wait for the command
                        speak(random.choice(GREETINGS), block=True)
                        command = strip_wake_phrase(listen(wait_s=6))
                else:
                    if state.state == SessionState.FOLLOW_UP:
                        audio.flush()         # drop audio captured while thinking
                    wait_s = 6 if state.state == SessionState.ACTIVE else 8
                    command = strip_wake_phrase(listen(wait_s=wait_s))

            if command:
                process_command(command)
                speech_q.join()               # reply (and mic resume) finished
                if state.state == SessionState.FOLLOW_UP:
                    state.restart_follow_up() # 8 s window starts NOW, not before TTS
                elif state.state == SessionState.STANDBY:
                    go_standby()
                continue

            # nothing usable heard
            if state.deadline is None or state.expired():
                go_standby()

        except KeyboardInterrupt:
            ui.shutdown_requested.set()
            break
        except Exception as exc:              # never leave the session stuck in THINKING
            print("Session error:", repr(exc))
            go_standby(play_beep=False)

if __name__ == "__main__":
    if not ui.is_available():
        print("Tkinter isn't available; starting the voice agent without the UI.")
        run_agent()
    else:
        ui.start(run_agent)