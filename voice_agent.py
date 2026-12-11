import datetime
import json
import re
import subprocess

import mlx_whisper
import requests
import sounddevice as sd
from scipy.io.wavfile import write
import collections
import queue
import threading
import time
from contextlib import contextmanager

import numpy as np
import ui
from junior_tools import (
    BASE_TOOLS, TOOLS as NEW_TOOLS, ctx, tools_prompt, SITE_ALIASES,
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
            subprocess.run(
                ["say", "-v", "Daniel", clean_for_speech(text)],
                check=False,
            )
        finally:
            speech_q.task_done()

threading.Thread(target=_tts_worker, daemon=True).start()

def speak(text, block=False):
    print("Agent:", text)
    ui.add_log(f"Agent: {text}")
    speech_q.put(text)
    if block:
        speech_q.join()
def ask_local_llm(messages, json_mode=False,max_tokens=300):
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

    if json_mode:
        payload["format"] = "json"

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"]

SYSTEM_PROMPT = """
You are the decision-making brain of a local Mac voice assistant.

Your job is to understand the user's intent, decide whether a tool is needed,
and return a valid action plan.

AVAILABLE TOOLS:

1. open_app
   Purpose: Open a supported Mac application.
   Arguments: {"app_name": "<app name>"}
   Examples: Chrome, Safari, Finder, VS Code, Calculator, Terminal, Notes.

2. open_website
   Purpose: Open a supported website directly in Chrome.
   Arguments: {"site": "<site name>"}
   Supported websites: YouTube, Google, Gmail, GitHub, GitLab,ChatGPT, LinkedIn, Stack Overflow.

3. google_search
   Purpose: Open Google search results in Chrome. Use when the user simply wants to search for something.
   Arguments: {"query": "<search query based on the user's own words>"}

4. search_and_answer
   Purpose: Search the web, read available webpages, and provide an answer based on the collected information.
   Use when the user asks to research, explain, summarize, or compare something using online information, or explicitly asks for current information from the web.
   Arguments: {"query": "<search query based on the user's own words>"}

5. tell_time
   Purpose: Tell the current date and time.
   Arguments: {}

6. take_screenshot
   Purpose: Take a screenshot of the Mac screen.
   Arguments: {}

7. open_folder
   Purpose: Open a supported Mac folder.
   Supported folders: Downloads, Desktop, Documents, Pictures,
   Movies, Music.
   Arguments: {"folder_name": "<folder name>"}

%%NEW_TOOLS%% 

OUTPUT FORMAT:

Return ONLY valid JSON in this structure:

{
    "actions": [
        {
            "tool": "tool_name",
            "arguments": {}
        }
    ],
    "response": "A short conversational response"
}


DECISION RULES:

1. Understand what the user actually wants before selecting a tool.

2. Use only the tools listed above. Never invent a tool or argument.

3. Use google_search when the user wants to see Google search results.
   Use search_and_answer when the user wants information researched
   and explained.

4. Do not use search_and_answer for every question.
   If the user asks a normal question that you can answer directly,
   respond using the response field and an empty actions list.

5. If the user asks to open an application, use open_app.

6. If the user asks to open a supported website, use open_website.

7. If the user asks for multiple operations, include all required actions
   in the correct order.

8. Do not add unnecessary actions.
   For example, google_search already opens Chrome, so do not add
   open_app before it.

9. If a requested application, website, or operation is unsupported,
   explain that in the response field. Do not invent alternatives.

10. Keep the response short and natural.

11. Do not claim an action has been completed. The Python program
    will execute the actions after receiving your plan.

12. Return valid JSON only. Do not include Markdown or explanations
    outside the JSON.

13. Arguments must come from the user's request, never from examples in this prompt.

"""
SYSTEM_PROMPT = SYSTEM_PROMPT.replace("%%NEW_TOOLS%%", tools_prompt())

def understand_command(command):

    now = datetime.datetime.now().strftime("%A, %Y-%m-%d %H:%M")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"[Current date and time: {now}]\n{command}"},
    ]

    try:
        result = ask_local_llm(messages, json_mode=True, max_tokens=220)
        print("\nRaw LLM output:", result)

        return json.loads(result)

    except Exception as e:
        print("LLM planning failed:", repr(e))
        return None
def _rms(block):
    return float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))

MIN_THRESHOLD = 150      # never go below this
MAX_NOISE_FLOOR = 500
noise_floor = 100.0


def calibrate_noise(seconds=1.2):
    """Measure ambient loudness once at startup (stay quiet for a second)."""
    global noise_floor
    block = int(SAMPLE_RATE * 0.03)
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="int16", blocksize=block) as stream:
        for _ in range(7):                       # drop the click when the mic opens
            stream.read(block)
        levels = [_rms(stream.read(block)[0]) for _ in range(int(seconds / 0.03))]
    noise_floor = min(float(np.percentile(levels, 20)), MAX_NOISE_FLOOR)
    print(f"Ambient noise level: {noise_floor:.0f}")


def record_until_silence(max_s=15, silence_ms=1600, wait_s=6,
                         sensitivity=1.0, min_speech_ms=240):
    global noise_floor
    block = int(SAMPLE_RATE * 0.03)
    max_silent = int(silence_ms / 30)
    min_loud = int(min_speech_ms / 30)
    threshold = max(noise_floor * 1.35, MIN_THRESHOLD) * sensitivity

    preroll = collections.deque(maxlen=14)        # ~400 ms kept before speech starts
    frames, started, silent = [], False, 0
    loud_blocks, consec, waited, peak = 0, 0, 0, 0.0

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="int16", blocksize=block) as stream:
        for _ in range(7):                        # drop the click when the mic opens
            stream.read(block)

        for _ in range(int(max_s / 0.03)):
            data, _overflow = stream.read(block)
            level = _rms(data)
            peak = max(peak, level)
            loud = level > threshold

            if started:
                frames.append(data)
                if loud:
                    loud_blocks += 1
                    silent = 0
                else:
                    silent += 1
                    if silent >= max_silent:
                        break
            else:
                preroll.append(data)
                consec = consec + 1 if loud else 0
                if consec >= 3:                   # ~90 ms of sustained energy = speech
                    started = True
                    frames.extend(preroll)
                    loud_blocks = consec
                else:
                    if not loud:
                        noise_floor = min(
                            0.95 * noise_floor + 0.05 * level,
                            MAX_NOISE_FLOOR,
                        )
                    waited += 1
                    if waited * 0.03 > wait_s:
                        break

    print(f"  [vad: noise={noise_floor:.0f} threshold={threshold:.0f} peak={peak:.0f}]")
    if loud_blocks < min_loud:
        return None
    return np.concatenate(frames).flatten().astype(np.float32) / 32768.0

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

def listen(sensitivity=1.0, wait_s=6, prompt=None, max_s=20, silence_ms=1600):
    print("\nListening...")
    with timed("record"):
        audio = record_until_silence(max_s=max_s, silence_ms=silence_ms,
                                     sensitivity=sensitivity, wait_s=wait_s)
    if audio is None:
        return ""

    with timed("stt"):
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=MODEL,
            language="en",
            initial_prompt= prompt or DEFAULT_PROMPT,
            condition_on_previous_text=False,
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

def confirm(question):
    speak(question, block=True)
    for attempt in range(3):
        reply = listen(sensitivity=0.6, wait_s=8, prompt=CONFIRM_PROMPT).lower()
        if re.search(r"\b(no|nope|cancel|don't|stop)\b", reply):
            return False
        if re.search(r"\b(yes|yeah|yep|yup|sure|ok|okay|confirm|go ahead|do it)\b", reply):
            return True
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
    return rest.strip(" :,.-")

def fast_route(command):
    """Deterministic routing for predictable commands. Returns a plan or None."""
    t = command.lower().strip(" .!?")
    if not t:
        return None
    plan = _site_search_plan(t)
    if plan:
        return _act("site_search", site=plan[0], query=plan[1])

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

def execute_actions(result, user_command):
    if not isinstance(result, dict):
        speak("I couldn't understand that request.")
        return

    actions = result.get("actions")
    if not isinstance(actions, list) or not actions:
        speak(result.get("response") or "I couldn't understand that request.")
        return
    
    deduped = []
    for a in actions:
        if not deduped or a != deduped[-1]:
                deduped.append(a)
        actions = deduped[:3]
   
    for action in actions:
        if not isinstance(action, dict):
            speak("Invalid action received.")
            return
        tool_name = action.get("tool")
        
        arguments = action.get("arguments") or {}
        if not isinstance(arguments, dict):
            speak("Invalid tool arguments.")
            return

        if tool_name == "respond":
            speak(str(arguments.get("message", "")))
            continue

        if tool_name not in TOOL_REGISTRY:
            speak("I don't have permission to perform that action.")
            return
       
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
            return

        try:
            print(f"Executing: {tool_name} {arguments}")
            TOOL_REGISTRY[tool_name](**arguments)
        except Exception as e:
            print("Tool execution failed:", repr(e))
            speak(f"I couldn't complete {tool_name.replace('_', ' ')}.")
            return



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
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": "hello"}],
            json_mode=True, max_tokens=20,
        )
    calibrate_noise()


def run_agent():
    ui.set_status("Getting ready...")
    warm_up()
    speak("Hello, I'm Junior. What can I do for you?", block=True)

    while not ui.shutdown_requested.is_set():
        try:
            speech_q.join()
            time.sleep(0.4)
            ui.set_status("Listening...")
            command = listen()

            if len(command) < 3:         # silence / Whisper junk
                continue
            if command.lower().strip(" .!?") in {"exit", "quit", "stop", "goodbye"}:
                speak("Goodbye.", block=True)
                ui.shutdown_requested.set()
                break
            
            ui.set_status("Working on it...")
            with timed("plan"):
                result = fast_route(command) or understand_command(command)
            with timed("execute"):
                execute_actions(result, command)
            speak("Is there anything else I can help you with?")
            ui.set_status("Ready")

        except KeyboardInterrupt:
            ui.shutdown_requested.set()
            break


if __name__ == "__main__":
    if not ui.is_available():
        print("Tkinter isn't available; starting the voice agent without the UI.")
        run_agent()
    else:
        ui.start(run_agent)