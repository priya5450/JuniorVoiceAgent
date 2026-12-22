"""Extra tools for Junior. Each tool is registered in TOOLS, and the
planner prompt is generated from that registry."""
import base64
import datetime as dt
import glob
import hashlib
import os
import pickle
import re
import shutil
import subprocess
import tempfile
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import time
import numpy as np
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from urllib.parse import quote_plus
# ---------------- config ----------------
HOME_CITY = "Indore"          # used for weather; change if this is wrong
CALENDAR_NAME = None          # None = first writable calendar, or e.g. "Work"
NEWS_FEED = "https://feeds.bbci.co.uk/news/rss.xml"
OLLAMA_BASE = "http://localhost:11434"
VISION_MODEL = "qwen2.5vl:3b"
EMBED_MODEL = "nomic-embed-text"
KB_DIR = os.path.expanduser("~/VoiceAgent/knowledge")
MIN_SCORE = 0.3               # doc-search relevance cutoff; tune by watching the printed scores

# voice_agent.py plugs these in at startup
ctx = SimpleNamespace(
    speak=print, llm=None, confirm=None, dictate=None, user_command="",
    selected_file="", search_matches=[],
)


# ---------------- base tools ----------------
def open_app(app_name):
    apps = {
        "chrome": "Google Chrome", "google chrome": "Google Chrome",
        "safari": "Safari", "finder": "Finder",
        "vscode": "Visual Studio Code", "vs code": "Visual Studio Code",
        "calculator": "Calculator", "terminal": "Terminal",
        "notes": "Notes", "music": "Music", "textedit": "TextEdit",
    }
    app = apps.get(app_name.lower())
    if not app:
        ctx.speak(f"I don't have {app_name} in my supported application list.")
        return
    try:
        subprocess.run(["open", "-a", app], check=True)
        ctx.speak(f"Opening {app}.")
    except Exception as e:
        ctx.speak(f"I couldn't open {app}.")
        print(e)


def open_website(site):
    websites = {
        "youtube": "https://www.youtube.com", "google": "https://www.google.com",
        "gmail": "https://mail.google.com", "github": "https://github.com",
        "gitlab": "https://gitlab.com", "chatgpt": "https://chatgpt.com",
        "linkedin": "https://www.linkedin.com",
        "stackoverflow": "https://stackoverflow.com",
    }
    url = websites.get(site.lower())
    if not url:
        ctx.speak(f"I don't know the website {site}.")
        return
    try:
        subprocess.run(["open", "-a", "Google Chrome", url], check=True)
        ctx.speak(f"Opening {site}.")
    except Exception as e:
        ctx.speak(f"I couldn't open {site}.")
        print(e)


def google_search(query):
    url = "https://www.google.com/search?q=" + quote_plus(query)
    try:
        subprocess.run(["open", "-a", "Google Chrome", url], check=True)
        ctx.speak(f"Opening Google search results for {query}.")
    except Exception as e:
        ctx.speak("I couldn't complete the Google search.")
        print(e)


def take_screenshot():
    try:
        folder = os.path.expanduser("~/Desktop")
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(folder, f"screenshot_{timestamp}.png")
        subprocess.run(["screencapture", path], check=True)
        ctx.speak("Screenshot taken and saved on your Desktop.")
    except Exception as e:
        ctx.speak("I couldn't take the screenshot.")
        print(e)


def tell_time():
    ctx.speak(dt.datetime.now().strftime(
        "It is %I:%M %p on %A, %d %B %Y."
    ))


def open_folder(folder_name):
    folders = {
        "downloads": "~/Downloads", "desktop": "~/Desktop",
        "documents": "~/Documents", "pictures": "~/Pictures",
        "movies": "~/Movies", "music": "~/Music",
    }
    path = folders.get(folder_name.lower())
    if not path:
        ctx.speak(f"I don't know the folder {folder_name}.")
        return
    try:
        subprocess.run(["open", os.path.expanduser(path)], check=True)
        ctx.speak(f"Opening {folder_name}.")
    except Exception as e:
        ctx.speak(f"I couldn't open {folder_name}.")
        print(e)


def search_web(query, n=3):
    try:
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=n))
    except Exception as e:
        print("Search failed:", repr(e))
        return []
    return [
        {
            "title": h.get("title", ""),
            "url": h.get("href", ""),
            "description": h.get("body", ""),
        }
        for h in hits if str(h.get("href", "")).startswith("http")
    ]


def read_webpage(url):
    response = requests.get(
        url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    content = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = [
        p.get_text(" ", strip=True)
        for p in content.find_all(["p", "h1", "h2", "h3"])
    ]
    return "\n".join(p for p in paragraphs if len(p) > 40)[:3000]


def search_and_answer(query):
    try:
        ctx.speak(f"Searching the web for {query}.")
        results = search_web(query)
        if not results:
            ctx.speak("I couldn't find any search results.")
            return
        research_content = ""
        for i, result in enumerate(results, 1):
            research_content += (
                f"\n\nSource {i}: {result['title']}\n"
                f"URL: {result['url']}\n"
                f"Description: {result['description']}\n"
            )
            try:
                webpage = read_webpage(result["url"])
                if webpage:
                    research_content += f"Article content:\n{webpage}\n"
            except Exception as e:
                print(f"Could not read {result['url']}: {e}")
        if not research_content.strip():
            ctx.speak("I found results but couldn't read their content.")
            return
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a research assistant. Answer the user's question using the supplied web search results. Be accurate, concise and conversational. Do not invent facts. Answer in at most 2-3 short sentences, plain text, no lists, no markdown, no URLs."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User question: {query}\n\n"
                    f"Web research:\n{research_content}\n\n"
                    "Summarize the findings and answer the question."
                ),
            },
        ]
        answer = ctx.llm(messages, max_tokens=400)
        print("\nResearch answer:\n", answer)
        ctx.speak(answer)
    except Exception as e:
        print("Research failed:", repr(e))
        ctx.speak("I couldn't complete the web research.")

# ---------------- helpers ----------------
def _int(value, default):
    m = re.search(r"\d+", str(value))
    return int(m.group()) if m else default


def _q(s):
    """Escape a string for AppleScript."""
    return str(s).replace("\\", "\\\\").replace('"', '\\"')


def _osascript(script):
    r = subprocess.run(["osascript", "-e", script],
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "osascript failed")
    return r.stdout.strip()


def _as_date(var, d):
    """AppleScript lines that build a date locale-independently."""
    return (f"set {var} to current date\n"
            f"set day of {var} to 1\n"
            f"set year of {var} to {d.year}\n"
            f"set month of {var} to {d.month}\n"
            f"set day of {var} to {d.day}\n"
            f"set hours of {var} to {d.hour}\n"
            f"set minutes of {var} to {d.minute}\n"
            f"set seconds of {var} to 0\n")


def _parse_dt(text):
    text = str(text).strip().replace("T", " ")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        text += " 09:00"
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %I:%M %p"):
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"Can't parse date/time: {text}")


def _spoken(d):
    return d.strftime("%A %d %B at %-I:%M %p")

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday",
             "friday", "saturday", "sunday"]


def resolve_when(text, now=None):
    """Spoken date/time -> datetime, or None. Deterministic on purpose:
    small LLMs are unreliable at date arithmetic."""
    now = now or dt.datetime.now()
    t = text.lower()

    m = re.search(r"\bin\s+(\d+|an?)\s+(minute|min|hour|hr)s?\b", t)
    if m:
        n = 1 if m.group(1) in ("a", "an") else int(m.group(1))
        unit = "hours" if m.group(2) in ("hour", "hr") else "minutes"
        return now + dt.timedelta(**{unit: n})

    day = None
    if "day after tomorrow" in t:
        day = now.date() + dt.timedelta(days=2)
    elif "tomorrow" in t:
        day = now.date() + dt.timedelta(days=1)
    elif re.search(r"\b(today|tonight)\b", t):
        day = now.date()
    else:
        m = re.search(r"\b(" + "|".join(_WEEKDAYS) + r")\b", t)
        if m:
            delta = (_WEEKDAYS.index(m.group(1)) - now.weekday()) % 7 or 7
            day = now.date() + dt.timedelta(days=delta)

    hm = None
    m = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*([ap])\.?m\b", t)      # 5pm, 3.30 pm, 3:30pm
    if m:
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if m.group(3) == "p" and h < 12:
            h += 12
        if m.group(3) == "a" and h == 12:
            h = 0
        hm = (h, mi)
    else:
        m = re.search(r"\bat\s+(\d{1,2})(?:[:.](\d{2}))?\b", t)           # at 5.00, at 17:30
        if m:
            h, mi = int(m.group(1)), int(m.group(2) or 0)
            if 1 <= h <= 7:            # "at 5" almost always means 5 pm
                h += 12
            hm = (h, mi)
    if "noon" in t:
        hm = (12, 0)

    if day is None and hm is None:
        return None
    hm = hm or (9, 0)
    if not (0 <= hm[0] <= 23 and 0 <= hm[1] <= 59):
        return None
    base = dt.datetime.combine(day or now.date(), dt.time(*hm))
    if day is None and base < now:     # time only, already passed today
        base += dt.timedelta(days=1)
    return base


def resolve_duration(text):
    m = re.search(r"\bfor\s+(\d+|an?|half an?)\s*(minute|min|hour|hr)s?\b", text.lower())
    if not m:
        return None
    g = m.group(1)
    n = 0.5 if g.startswith("half") else 1 if g in ("a", "an") else int(g)
    return int(n * (60 if m.group(2) in ("hour", "hr") else 1))


def _ensure_running(app):
    """Launch an app in the background and wait until AppleScript can see it."""
    if app == "Calendar":
        subprocess.run(["open", "-a", app], check=False)
        time.sleep(1)
        return
    if _osascript(f'application "{app}" is running') == "true":
        return
    subprocess.run(["open", "-g", "-a", app], check=False)
    for _ in range(20):
        time.sleep(0.5)
        if _osascript(f'application "{app}" is running') == "true":
            time.sleep(1.0)
            return


def _app_script(app, script):
    _ensure_running(app)
    try:
        return _osascript(script)
    except RuntimeError as e:
        if "-600" in str(e):           # app wasn't ready yet: wait and retry once
            time.sleep(2)
            _ensure_running(app)
            return _osascript(script)
        raise

def _compose(instruction, data, sentences=5, max_tokens=250):
    messages = [
        {"role": "system", "content": (
            "You are a voice assistant. Reply in plain spoken English, at most {sentences} short sentences, no lists, no markdown, no URLs. "
            "Use only the facts provided and never invent details. " + instruction)},
        {"role": "user", "content": data},
    ]
    return ctx.llm(messages, max_tokens=max_tokens)


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception as e:
        print(f"{fn.__name__} failed:", repr(e))
        return None


# ---------------- 1. calendar ----------------
def _calendar_text(days, upcoming_only=True):
    exe = shutil.which("icalBuddy")
    out = ""
    if exe:
        spec = "eventsToday" if days <= 0 else f"eventsToday+{days}"
        cmd = [exe, "-nc", "-nrd", "-iep", "title,datetime",
               "-df", "%A %B %e", "-tf", "%l:%M %p", "-b", "- "]
        if upcoming_only:
            cmd.append("-n")
        cmd.append(spec)
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    if not out.strip():
        script = ('tell application "Calendar"\n'
                  '  tell first calendar whose writable is true\n'
                  '    set cutoff to (current date) + '
                  f'({days if days > 0 else 1} * days)\n'
                  '    get {summary, start date} of '
                  '(every event whose start date >= current date and '
                  'start date <= cutoff)\n'
                  '  end tell\n'
                  'end tell')
        out = _osascript(script)
    return re.sub(r"[ \t]+", " ", out).strip()


def get_calendar(days="7"):
    days = max(1, min(_int(days, 7), 30))
    try:
        raw = _calendar_text(days)
    except RuntimeError as e:
        ctx.speak(str(e))
        return
    print("Calendar raw:\n", raw)
    if not raw:
        ctx.speak(f"You have nothing scheduled in the next {days} days.")
        return
    ctx.speak(_compose(
        "Read out the user's upcoming events in order, giving the day and "
        "start time of each. Mention every event.",
        raw, sentences=8, max_tokens=300))

def system_brightness(action, steps="3"):
    code = {"up": 144, "down": 145}.get(action.lower().strip())
    if code is None:
        ctx.speak("I can turn the brightness up or down.")
        return
    n = max(1, min(_int(steps, 3), 16))
    try:
        _osascript('tell application "System Events"\n'
                   f"  repeat {n} times\n    key code {code}\n    delay 0.05\n  end repeat\n"
                   "end tell")
        ctx.speak(f"Brightness {action.lower().strip()}.")
    except RuntimeError as e:
        if "1002" in str(e) or "not allowed" in str(e):
            subprocess.run(
                ["open", "x-apple.systempreferences:"
                 "com.apple.preference.security?Privacy_Accessibility"],
                check=False,
            )
            ctx.speak("Please allow Terminal to control your computer in System Settings.")
        else:
            raise
def schedule_event(title, start="", duration_minutes="60"):
    cmd = ctx.user_command or ""
    title = re.sub(r"^(schedule[rd]?|book)\s+(a|an|the)?\s*", "", title, flags=re.I).strip() or title

    begin = resolve_when(cmd)
    if begin is None and start and re.search(r"\d", cmd):     # fallback to planner's value
        try:
            begin = _parse_dt(start)
        except ValueError:
            pass
    if begin is None:
        ctx.speak("What day and time? Say it like: schedule design review tomorrow at 3 PM.")
        return

    mins = resolve_duration(cmd) or max(5, _int(duration_minutes, 60))
    end = begin + dt.timedelta(minutes=mins)
    if begin < dt.datetime.now() - dt.timedelta(minutes=5):
        ctx.speak("That time is already in the past.")
        return
    if not ctx.confirm(f"I'll schedule {title} on {_spoken(begin)} for {mins} minutes. Should I go ahead?"):
        ctx.speak("Okay, I won't schedule it.")
        return

    cal = f'calendar "{_q(CALENDAR_NAME)}"' if CALENDAR_NAME else "first calendar whose writable is true"
    script = (_as_date("s", begin) + _as_date("e", end) +
              'tell application "Calendar"\n'
              f"  set cal to {cal}\n"
              f'  tell cal to make new event with properties {{summary:"{_q(title)}", start date:s, end date:e}}\n'
              "end tell")
    _app_script("Calendar", script)
    ctx.speak("Done. It's on your calendar.")


def update_event(title, start="", duration_minutes="60", new_title=""):
    cmd = ctx.user_command or ""
    begin = resolve_when(cmd)
    if begin is None and start and re.search(r"\d", cmd):
        try:
            begin = _parse_dt(start)
        except ValueError:
            pass
    if begin is None:
        ctx.speak("What new day and time should I use?")
        return
    mins = resolve_duration(cmd) or max(5, _int(duration_minutes, 60))
    end = begin + dt.timedelta(minutes=mins)
    if not ctx.confirm(f"I'll move the meeting matching {title} to {_spoken(begin)}. Should I go ahead?"):
        ctx.speak("Okay, I won't update it.")
        return
    script = (_as_date("s", begin) + _as_date("e", end) +
              'tell application "Calendar"\n'
              '  tell first calendar whose writable is true\n'
              f'    set matches to every event whose summary contains "{_q(title)}"\n'
              '    if (count of matches) is 0 then return "not found"\n'
              '    set evt to item 1 of matches\n'
              '    set end date of evt to e\n'
              '    set start date of evt to s\n'
              f'    if "{_q(new_title)}" is not "" then set summary of evt to "{_q(new_title)}"\n'
              '    return "updated"\n'
              '  end tell\n'
              'end tell')
    result = _app_script("Calendar", script)
    ctx.speak("Updated the meeting." if result == "updated"
              else "I couldn't find that meeting.")


def delete_event(title=""):
    title = title.strip()
    target = resolve_when(ctx.user_command or "")
    if not title and target is None:
        ctx.speak("Which meeting or what time should I delete?")
        return
    description = f"matching {title}" if title else f"at {_spoken(target)}"
    if not ctx.confirm(f"I'll delete the meeting {description}. Should I go ahead?"):
        ctx.speak("Okay, I won't delete it.")
        return
    pre = _as_date("target", target) if target else ""
    match = 'every event'
    if title:
        match += f' whose summary contains "{_q(title)}"'
    if target:
        if title:
            match += ' and start date is target'
        else:
            match = 'every event whose start date is target'
    script = (pre +
              'tell application "Calendar"\n'
              '  tell first calendar whose writable is true\n'
              f'    set matches to {match}\n'
              '    if (count of matches) is 0 then return "not found"\n'
              '    repeat with evt in matches\n'
              '      delete evt\n'
              '    end repeat\n'
              '    return "deleted"\n'
              '  end tell\n'
              'end tell')
    result = _app_script("Calendar", script)
    ctx.speak("Deleted the matching meeting." if result == "deleted"
              else "I couldn't find that meeting.")


def add_reminder(text, when=""):
    cmd = ctx.user_command or ""
    d = resolve_when(cmd)
    if d is None and when and re.search(r"\d", cmd):
        try:
            d = _parse_dt(when)
        except ValueError:
            d = None
    props, pre, label = f'name:"{_q(text)}"', "", ""
    if d:
        pre = _as_date("r", d)
        props += ", remind me date:r"
        label = f" for {_spoken(d)}"
    _app_script("Reminders",
                pre + f'tell application "Reminders" to make new reminder with properties {{{props}}}')
    ctx.speak(f"Reminder added{label}.")


def delete_reminder(title=""):
    title = title.strip()
    if not title:
        ctx.speak("Which reminder should I delete?")
        return
    if not ctx.confirm(f"I'll delete the reminder matching {title}. Should I go ahead?"):
        ctx.speak("Okay, I won't delete it.")
        return
    match = (f'  set matches to every reminder whose name contains "{_q(title)}"\n'
             '  if (count of matches) is 0 then return "not found"\n'
             '  set matchReminder to item 1 of matches\n'
             if title.lower() != "reminder" else
             '  if (count of reminders) is 0 then return "not found"\n'
             '  set matchReminder to first reminder\n')
    script = ('tell application "Reminders"\n'
              f'{match}'
              '  delete matchReminder\n'
              '  return "deleted"\n'
              'end tell')
    result = _app_script("Reminders", script)
    ctx.speak("Deleted the matching reminder." if result == "deleted"
              else "I couldn't find that reminder.")


def update_reminder(title, text="", when=""):
    title = title.strip()
    text = text.strip()
    d = resolve_when(ctx.user_command or "")
    if d is None and when and re.search(r"\d", ctx.user_command or ""):
        try:
            d = _parse_dt(when)
        except ValueError:
            d = None
    if not text and d is None:
        ctx.speak("What should I change in the reminder?")
        return
    if not ctx.confirm(f"I'll update the reminder matching {title}. Should I go ahead?"):
        ctx.speak("Okay, I won't update it.")
        return
    pre = _as_date("r", d) if d else ""
    date_line = "set remind me date of item to r" if d else ""
    match = (f'  set matches to every reminder whose name contains "{_q(title)}"\n'
             '  if (count of matches) is 0 then return "not found"\n'
             '  set matchReminder to item 1 of matches\n'
             if title else
             '  if (count of reminders) is 0 then return "not found"\n'
             '  set matchReminder to first reminder\n')
    script = ('tell application "Reminders"\n'
              f'{match}'
              f'  if "{_q(text)}" is not "" then set name of matchReminder to "{_q(text)}"\n'
              f'  {date_line.replace("item", "matchReminder")}\n'
              '  return "updated"\n'
              'end tell')
    if d:
        script = pre + script
    result = _app_script("Reminders", script)
    ctx.speak("Updated the reminder." if result == "updated"
              else "I couldn't find that reminder.")

def _dur(secs):
    m, s = divmod(int(secs), 60)
    parts = []
    if m:
        parts.append(f"{m} minute{'s' if m != 1 else ''}")
    if s:
        parts.append(f"{s} second{'s' if s != 1 else ''}")
    return " ".join(parts) or "0 seconds"


def set_timer(minutes, label=""):
    secs = float(re.search(r"\d+(\.\d+)?", str(minutes)).group()) * 60

    def done():
        ctx.speak(f"Your {label or 'timer'} is done.")
        subprocess.run(["afplay", "/System/Library/Sounds/Glass.aiff"], check=False)

    t = threading.Timer(secs, done)
    t.daemon = True
    t.start()
    ctx.speak(f"Timer set for {_dur(secs)}.")

_DICTATION_LEAD = re.compile(
    r"^(?:(?:yes|yeah|ok|okay|so|um|uh)[, ]*)?(?:please[, ]*)?"
    r"(?:(?:take|make|add|write|save)(?: down)?(?: a)? note|note(?: down)?|write down)"
    r"(?: that)?[, ]*", re.I)


def _clean_dictation(text):
    """'Yes, please note that I ordered a fan' -> 'I ordered a fan'."""
    cleaned = _DICTATION_LEAD.sub("", text.strip()).strip()
    return (cleaned[:1].upper() + cleaned[1:]) if cleaned else text.strip()


def add_note(text=""):
    text = (text or "").strip()
    if not text:                                   # no content yet -> take dictation
        ctx.speak("Go ahead, I'm listening.", block=True)
        time.sleep(0.3)
        text = (ctx.dictate() or "").strip() if ctx.dictate else ""
        if not text:
            ctx.speak("I didn't catch anything, so I didn't save a note.")
            return
    text = _clean_dictation(text)
    try:
        # `show` opens the new note in a window; plain `activate` can leave Notes
        # running with no window (looks like "it didn't open").
        _app_script("Notes", 'tell application "Notes"\n'
                             'activate\n'
                             f'set n to make new note with properties {{body:"{_q(text)}"}}\n'
                             'show n\n'
                             'end tell')
        ctx.speak("Saved your note in Notes.")
    except Exception as e:
        print("Notes failed, using file fallback:", e)
        path = os.path.expanduser("~/Documents/voice_notes.md")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"- {dt.datetime.now():%Y-%m-%d %H:%M} {text}\n")
        ctx.speak(f"Notes wasn't available, so I saved your note here: {path}")


def delete_note(title=""):
    title = title.strip()
    if not title:
        ctx.speak("Which note should I delete?")
        return
    if not ctx.confirm(f"I'll delete the note matching {title}. Should I go ahead?"):
        ctx.speak("Okay, I won't delete it.")
        return
    match = (f'  if (count of (every note whose name contains "{_q(title)}")) is 0 '
             'then return "not found"\n'
             f'  delete first note whose name contains "{_q(title)}"\n'
             if title.lower() != "note" else
             '  if (count of notes) is 0 then return "not found"\n'
             '  delete first note\n')
    script = ('tell application "Notes"\n'
              f'{match}'
              '  return "deleted"\n'
              'end tell')
    result = _app_script("Notes", script)
    ctx.speak("Deleted the matching note." if result == "deleted"
              else "I couldn't find that note.")


def update_note(title, text=""):
    title = title.strip()
    text = text.strip()
    if not title:
        ctx.speak("Tell me the note title and the new text.")
        return
    if not text:
        ctx.speak("What should the new note text be?", block=True)
        text = (ctx.dictate() or "").strip() if ctx.dictate else ""
        if not text:
            ctx.speak("I didn't catch the new note text.")
            return
    if not ctx.confirm(f"I'll update the note matching {title}. Should I go ahead?"):
        ctx.speak("Okay, I won't update it.")
        return
    script = ('tell application "Notes"\n'
              f'  set matches to every note whose name contains "{_q(title)}"\n'
              '  if (count of matches) is 0 then return "not found"\n'
              f'  set body of item 1 of matches to "{_q(text)}"\n'
              '  return "updated"\n'
              'end tell')
    result = _app_script("Notes", script)
    ctx.speak("Updated the note." if result == "updated"
              else "I couldn't find that note.")

# ---------------- 3. weather, news, briefing ----------------
_geo_cache = {}
WMO = {0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
       45: "foggy", 48: "foggy", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
       61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
       75: "heavy snow", 80: "rain showers", 81: "rain showers", 82: "heavy rain showers",
       95: "a thunderstorm", 96: "a thunderstorm with hail", 99: "a thunderstorm with hail"}


def _weather_text(city=""):
    city = (city or "").strip() or HOME_CITY
    if city not in _geo_cache:
        g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": city, "count": 1}, timeout=8).json()
        r = g["results"][0]
        _geo_cache[city] = (r["latitude"], r["longitude"], r["name"])
    lat, lon, name = _geo_cache[city]
    w = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 1,
        "current": "temperature_2m,weather_code",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
    }, timeout=8).json()
    cur, day = w["current"], w["daily"]
    return (f"In {name} it's {cur['temperature_2m']:.0f} degrees and "
            f"{WMO.get(cur['weather_code'], 'unsettled')}. Today's high is "
            f"{day['temperature_2m_max'][0]:.0f}, the low is {day['temperature_2m_min'][0]:.0f}, "
            f"with a {day['precipitation_probability_max'][0]} percent chance of rain.")


def get_weather(city=""):
    try:
        ctx.speak(_weather_text(city))
    except Exception as e:
        print("weather failed:", repr(e))
        ctx.speak("I couldn't get the weather right now.")


def _news_headlines(n=3):
    r = requests.get(NEWS_FEED, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    root = ET.fromstring(r.content)
    return [i.findtext("title", "").strip() for i in root.iter("item")][:n]


def morning_briefing():
    ctx.speak("Pulling your briefing together.")
    with ThreadPoolExecutor(3) as ex:
        f_cal = ex.submit(_safe, _calendar_text, 0, False)
        f_wx = ex.submit(_safe, _weather_text, "")
        f_news = ex.submit(_safe, _news_headlines, 3)
        cal, wx, news = f_cal.result(), f_wx.result(), f_news.result()

    now = dt.datetime.now()
    data = (f"Today is {now:%A %d %B}, it is {now:%-I:%M %p}.\n\n"
            f"CALENDAR TODAY:\n{cal if cal else 'No events today.'}\n\n"
            f"WEATHER:\n{wx or 'unavailable'}\n\n"
            "TOP HEADLINES:\n" + ("\n".join(f"- {h}" for h in news) if news else "unavailable"))
    print(data)
    ctx.speak(_compose(
        "Give a friendly morning briefing: a short greeting with the date, "
        "today's schedule, the weather, then the two most interesting headlines. "
        "Skip any section marked unavailable.", data, sentences=7, max_tokens=320))


# ---------------- 5. system control ----------------
def system_volume(action, level=""):
    action = action.lower().strip()
    if action == "mute":
        _osascript("set volume with output muted")
        ctx.speak("Muted.")
        return
    if action == "unmute":
        _osascript("set volume without output muted")
        ctx.speak("Unmuted.")
        return
    try:
        cur = int(_osascript("output volume of (get volume settings)"))
    except ValueError:
        cur = 50
    if action == "up":
        new = cur + 10
    elif action == "down":
        new = cur - 10
    elif action == "set":
        new = _int(level, cur)
    else:
        ctx.speak("I can turn the volume up, down, mute it, or set a level.")
        return
    new = max(0, min(100, new))
    _osascript(f"set volume output volume {new}")
    ctx.speak(f"Volume {new} percent.")


def get_battery():
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    m = re.search(r"(\d+)%;\s*([^;]+);", out)
    if not m:
        ctx.speak("I couldn't read the battery.")
        return
    pct, state = m.group(1), m.group(2).strip()
    msg = f"Battery is at {pct} percent and {state}."
    t = re.search(r"(\d+):(\d+) remaining", out)
    if t and state == "discharging":
        msg += f" About {int(t.group(1))} hours {int(t.group(2))} minutes left."
    ctx.speak(msg)


def media_control(action):
    action = action.lower().strip()
    running = _osascript('application "Spotify" is running') == "true"
    app = "Spotify" if running else "Music"
    if action == "now_playing":
        try:
            info = _osascript(f'tell application "{app}" to (name of current track) & " by " & (artist of current track)')
            ctx.speak(f"Now playing {info}.")
        except RuntimeError:
            ctx.speak("Nothing is playing right now.")
        return
    verbs = {"play": "play", "pause": "pause", "next": "next track", "previous": "previous track"}
    if action not in verbs:
        ctx.speak("I can play, pause, skip, go back, or tell you what's playing.")
        return
    _osascript(f'tell application "{app}" to {verbs[action]}')
    ctx.speak(f"{action.capitalize()}, in {app}.")


def play_music(query):
    query = query.strip()
    if not query:
        ctx.speak("What song should I play?")
        return
    script = ('tell application "Music"\n'
              f'  set matches to search playlist "Library" for "{_q(query)}" only songs\n'
              '  if (count of matches) is 0 then return "not found"\n'
              '  play item 1 of matches\n'
              '  return "playing"\n'
              'end tell')
    result = _app_script("Music", script)
    ctx.speak(f"Playing {query}." if result == "playing"
              else f"I couldn't find {query} in your Music library.")


def run_shortcut(name):
    names = subprocess.run(["shortcuts", "list"], capture_output=True, text=True).stdout.splitlines()
    match = next((n for n in names if n.lower() == name.lower().strip()), None)
    if not match:
        ctx.speak(f"I don't see a shortcut called {name}.")
        return
    subprocess.run(["shortcuts", "run", match], timeout=60, check=False)
    ctx.speak(f"Ran {match}.")


# ---------------- 6. screen understanding ----------------
def describe_screen(question="What is on my screen?"):
    ctx.speak("Let me take a look.")
    path = os.path.join(tempfile.gettempdir(), "junior_screen.jpg")
    subprocess.run(["screencapture", "-x", "-t", "jpg", path], check=True)
    subprocess.run(["sips", "-Z", "1280", path], capture_output=True)   # fewer image tokens
    with open(path, "rb") as fh:
        img = base64.b64encode(fh.read()).decode()
    os.remove(path)

    payload = {
        "model": VISION_MODEL, "stream": False, "keep_alive": "0m",
        "options": {"temperature": 0.2, "num_predict": 200, "num_ctx": 6144},
        "messages": [
            {"role": "system", "content": "You are a voice assistant looking at the user's screenshot. "
             "Answer in at most 4 short sentences, plain spoken English, no markdown."},
            {"role": "user", "content": question, "images": [img]},
        ],
    }
    r = requests.post(f"{OLLAMA_BASE}/api/chat", json=payload, timeout=300)
    if r.status_code == 404:
        ctx.speak(f"The vision model isn't installed. Run ollama pull {VISION_MODEL}.")
        return
    r.raise_for_status()
    ctx.speak(r.json()["message"]["content"])
    threading.Thread(
        target=lambda: _safe(ctx.llm, [{"role": "user", "content": "hi"}], False, 1),
        daemon=True).start()


# ---------------- 7. document Q&A (local RAG) ----------------
_index = None


def _search_root(folder=""):
    home = os.path.expanduser("~")
    aliases = {
        "": home,
        "home": home,
        "documents": os.path.join(home, "Documents"),
        "downloads": os.path.join(home, "Downloads"),
        "desktop": os.path.join(home, "Desktop"),
        "knowledge": KB_DIR,
    }
    root = aliases.get(folder.lower().strip(), os.path.expanduser(folder))
    root = os.path.abspath(root)
    if os.path.commonpath([root, home]) != home:
        raise ValueError("Search folder must be inside your home folder.")
    if not os.path.isdir(root):
        raise ValueError(f"I couldn't find the folder {folder}.")
    return root


def find_file(query, folder="", extension=""):
    query = query.strip()
    extension = extension.lower().strip().lstrip(".")
    selection_match = re.search(
        r"\b(first|second|third|1st|2nd|3rd)\b", query.lower()
    )
    selection = {
        "first": 0, "1st": 0,
        "second": 1, "2nd": 1,
        "third": 2, "3rd": 2,
    }.get(selection_match.group(1) if selection_match else "", None)
    if selection_match:
        query = query[:selection_match.start()] + query[selection_match.end():]

    filename_ext = os.path.splitext(query)[1].lower().lstrip(".")
    if filename_ext:
        extension = extension or filename_ext
        query = os.path.splitext(query)[0]

    ext_match = re.search(
        r"\b(pdf|text|markdown)\b", query.lower()
    )
    if ext_match:
        extension = extension or {
            "text": "txt", "markdown": "md",
        }.get(ext_match.group(1), ext_match.group(1))
        query = re.sub(
            r"\b(pdf|text|markdown)\b", " ", query, flags=re.I
        )

    query = re.sub(
        r"\b(?:any|some|a|the|file|files)\b", " ", query, flags=re.I
    )
    query = re.sub(r"\s+", " ", query).strip()
    if not query and not extension:
        ctx.speak("What file name should I search for?")
        return []
    try:
        root = _search_root(folder)
    except ValueError as e:
        ctx.speak(str(e))
        return []

    allowed = {extension} if extension else {"txt", "md", "pdf"}
    terms = re.findall(r"[a-z0-9]+", query.lower())
    skipped = {
        ".git", ".cache", ".copilot", ".ollama", ".Trash", "Library",
        "Applications", "node_modules", "site-packages", "venv", ".venv",
        "__pycache__",
    }
    def scan(search_extensions):
        found = []
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in skipped]
            for name in files:
                ext = os.path.splitext(name)[1].lower().lstrip(".")
                if ext not in search_extensions:
                    continue
                normalized = re.sub(r"[^a-z0-9]+", " ", name.lower())
                if terms and not all(term in normalized for term in terms):
                    continue
                found.append({
                    "name": name,
                    "path": os.path.join(dirpath, name),
                })
                if len(found) >= 10:
                    break
            if len(found) >= 10:
                break
        return found

    matches = scan(allowed)
    if not matches and extension not in {"txt", "md", "pdf"}:
        matches = scan({"txt", "md", "pdf"})

    ctx.search_matches = matches
    ctx.selected_file = (
        matches[0]["path"] if len(matches) == 1
        else matches[selection]["path"] if selection is not None and selection < len(matches)
        else ""
    )
    if not matches:
        label = query or extension.upper()
        ctx.speak(f"I couldn't find a file matching {label}.")
        return []
    if len(matches) == 1:
        match = matches[0]
        ctx.speak(f"I found {match['name']} at {match['path']}.")
    elif ctx.selected_file:
        match = matches[selection]
        ctx.speak(f"I selected {match['name']} at {match['path']}.")
    else:
        lines = "\n".join(
            f"{i}. {m['name']} — {m['path']}"
            for i, m in enumerate(matches, 1)
        )
        ctx.speak(f"I found {len(matches)} files. {lines}")
    return matches


def _read_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".md"):
        with open(path, encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    if ext:
        raise ValueError(f"Unsupported document type: {ext}")
    return ""


def _chunks(text, size=180, overlap=40):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]


def _embed(texts, prefix):
    vecs = []
    for i in range(0, len(texts), 16):
        batch = [prefix + t for t in texts[i:i + 16]]
        r = requests.post(f"{OLLAMA_BASE}/api/embed",
                          json={"model": EMBED_MODEL, "input": batch, "keep_alive": "10m"},
                          timeout=120)
        r.raise_for_status()
        vecs.extend(r.json()["embeddings"])
    v = np.array(vecs, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def _load_index(path="", embedding_dim=None):
    global _index
    os.makedirs(KB_DIR, exist_ok=True)
    if path:
        path = os.path.abspath(os.path.expanduser(path))
        files = [path] if os.path.isfile(path) else []
        cache = os.path.join(
            KB_DIR,
            ".index_" + hashlib.sha256(path.encode()).hexdigest()[:12] + ".pkl",
        )
    else:
        files = sorted(f for f in glob.glob(os.path.join(KB_DIR, "*"))
                       if f.lower().endswith((".txt", ".md", ".pdf")))
        cache = os.path.join(KB_DIR, ".index.pkl")
    sig = [(os.path.abspath(f), os.path.getmtime(f)) for f in files]
    if (_index and _index["sig"] == sig
            and (embedding_dim is None
                 or (_index["vecs"] is not None
                     and _index["vecs"].ndim == 2
                     and _index["vecs"].shape[1] == embedding_dim))):
        return _index
    if os.path.exists(cache):
        with open(cache, "rb") as fh:
            saved = pickle.load(fh)
        if (saved["sig"] == sig
                and (embedding_dim is None
                     or (saved["vecs"] is not None
                         and saved["vecs"].ndim == 2
                         and saved["vecs"].shape[1] == embedding_dim))):
            _index = saved
            return _index
    chunks = [{"file": os.path.basename(f), "text": c}
              for f in files for c in _chunks(_read_file(f)) if c.strip()]
    if not chunks:
        _index = {"sig": sig, "chunks": [], "vecs": None}
        return _index
    ctx.speak("Indexing your documents. This only happens when they change.")
    vecs = _embed([c["text"] for c in chunks], "search_document: ")
    _index = {"sig": sig, "chunks": chunks, "vecs": vecs}
    with open(cache, "wb") as fh:
        pickle.dump(_index, fh)
    return _index


def _resolve_file_reference(reference=""):
    reference = reference.strip()
    if not reference:
        return ctx.selected_file
    path = os.path.abspath(os.path.expanduser(reference))
    if os.path.isfile(path):
        return path
    if reference.lower() in {"first", "1"}:
        index = 0
    elif reference.lower() in {"second", "2"}:
        index = 1
    elif reference.lower() in {"third", "3"}:
        index = 2
    else:
        index = None
    matches = getattr(ctx, "search_matches", [])
    if index is not None and index < len(matches):
        return matches[index]["path"]
    for match in matches:
        if reference.lower() in match["name"].lower():
            return match["path"]
    return ""


def ask_documents(question, path=""):
    resolved = _resolve_file_reference(path)
    if not resolved and getattr(ctx, "search_matches", []):
        ctx.speak("I found multiple files. Say first, second, or third to choose one.")
        return
    try:
        qv = _embed([question], "search_query: ")[0]
        idx = _load_index(resolved, embedding_dim=qv.shape[0])
    except ValueError as e:
        ctx.speak(str(e))
        return
    if not idx["chunks"]:
        if resolved:
            ctx.speak(f"I couldn't read that file: {resolved}")
        else:
            ctx.speak(f"Your knowledge folder is empty. Put PDFs or text files in {KB_DIR}.")
        return
    scores = idx["vecs"] @ qv
    top = np.argsort(scores)[::-1][:3]
    print("Doc scores:", [(idx["chunks"][i]["file"], round(float(scores[i]), 3)) for i in top])
    if scores[top[0]] < MIN_SCORE:
        ctx.speak("I couldn't find anything relevant in your documents.")
        return
    context = "\n\n".join(f"[{idx['chunks'][i]['file']}]\n{idx['chunks'][i]['text']}" for i in top)
    answer = _compose(
        "Answer the question using only the excerpts. If they don't contain the answer, say so.",
        f"Question: {question}\n\nExcerpts:\n{context}", sentences=3, max_tokens=200)
    files = sorted({idx["chunks"][i]["file"] for i in top})
    source = resolved or ", ".join(files)
    ctx.speak(f"{answer} Source: {source}")
# ---------------- search inside a site ----------------
SEARCH_URLS = {
    "youtube": "https://www.youtube.com/results?search_query=",
    "google": "https://www.google.com/search?q=",
    "github": "https://github.com/search?q=",
    "stackoverflow": "https://stackoverflow.com/search?q=",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search=",
    "linkedin": "https://www.linkedin.com/search/results/all/?keywords=",
    "maps": "https://www.google.com/maps/search/",
}
SITE_ALIASES = {
    "youtube": "youtube", "you tube": "youtube", "google": "google",
    "github": "github", "git hub": "github", "stack overflow": "stackoverflow",
    "stackoverflow": "stackoverflow", "wikipedia": "wikipedia",
    "linkedin": "linkedin", "google maps": "maps", "maps": "maps",
}
SITE_NAMES = {"youtube": "YouTube", "google": "Google", "github": "GitHub",
              "stackoverflow": "Stack Overflow", "wikipedia": "Wikipedia",
              "linkedin": "LinkedIn", "maps": "Google Maps"}


def site_search(site, query):
    key = SITE_ALIASES.get(site.lower().strip())
    if not key:
        ctx.speak(f"I don't know how to search {site}.")
        return
    subprocess.run(["open", "-a", "Google Chrome", SEARCH_URLS[key] + quote_plus(query)], check=True)
    ctx.speak(f"Searching {SITE_NAMES[key]} for {query}.")

# ---------------- registry ----------------
BASE_TOOLS = {
    "open_app": {
        "fn": open_app, "required": ["app_name"],
        "desc": "Open a supported Mac application.",
        "args": {"app_name": "application name"}},
    "open_website": {
        "fn": open_website, "required": ["site"],
        "desc": "Open a supported website.",
        "args": {"site": "website name"}},
    "google_search": {
        "fn": google_search, "required": ["query"],
        "desc": "Open Google search results.",
        "args": {"query": "search query"}},
    "take_screenshot": {
        "fn": take_screenshot, "required": [],
        "desc": "Take a screenshot and save it on the Desktop.",
        "args": {}},
    "tell_time": {
        "fn": tell_time, "required": [],
        "desc": "Tell the current date and time.",
        "args": {}},
    "open_folder": {
        "fn": open_folder, "required": ["folder_name"],
        "desc": "Open a supported Mac folder.",
        "args": {"folder_name": "folder name"}},
    "search_and_answer": {
        "fn": search_and_answer, "required": ["query"],
        "desc": "Search the web and answer a question.",
        "args": {"query": "the user's question"}},
}


TOOLS = {
    "get_calendar": {
        "fn": get_calendar, "required": [],
        "desc": "Read the user's upcoming calendar events (meetings, schedule, agenda).",
        "args": {"days": "number of days ahead, default 7"}},
    "schedule_event": {
        "fn": schedule_event, "required": ["title"],
        "desc": "Create a calendar event or meeting at a specific day and time. "
                "NOT for reminders: if the user says 'remind me', use add_reminder.",
        "args": {"title": "event title", "start": "start as YYYY-MM-DD HH:MM, 24-hour local time",
                 "duration_minutes": "length in minutes, default 60"}},
    "delete_event": {
        "fn": delete_event, "required": [],
        "desc": "Delete a calendar event or meeting.",
        "args": {"title": "part of the meeting or event title"}},
    "update_event": {
        "fn": update_event, "required": ["title"],
        "desc": "Move or rename a calendar event or meeting.",
        "args": {"title": "part of the existing event title", "start": "new start as YYYY-MM-DD HH:MM",
                 "duration_minutes": "new duration in minutes", "new_title": "optional new title"}},
    "add_reminder": {
        "fn": add_reminder, "required": ["text"],
        "desc": "Add a reminder. Use whenever the user says 'remind me' or asks for a reminder.",
        "args": {"text": "what to be reminded of", "when": "optional time as YYYY-MM-DD HH:MM, 24-hour"}},
    "delete_reminder": {
        "fn": delete_reminder, "required": ["title"],
        "desc": "Delete a reminder.",
        "args": {"title": "part of the reminder text"}},
    "update_reminder": {
        "fn": update_reminder, "required": [],
        "desc": "Update a reminder's text or time.",
        "args": {"title": "part of the existing reminder text", "text": "new reminder text",
                 "when": "new time as YYYY-MM-DD HH:MM"}},
    "set_timer": {
        "fn": set_timer, "required": ["minutes"],
        "desc": "Start a countdown timer that speaks when it finishes.",
        "args": {"minutes": "duration in minutes as a number", "label": "optional name"}},
   
    "morning_briefing": {
        "fn": morning_briefing, "required": [],
        "desc": "Spoken briefing with today's calendar, weather and top news. Use for 'brief me', "
                "'morning briefing', 'what does my day look like'.",
        "args": {}},
    "get_weather": {
        "fn": get_weather, "required": [],
        "desc": "Tell today's weather.",
        "args": {"city": "optional city name, leave out for the default city"}},
    "system_volume": {
        "fn": system_volume, "required": ["action"],
        "desc": "Change the Mac's volume.",
        "args": {"action": "one of: up, down, mute, unmute, set", "level": "0-100, only for set"}},
    "get_battery": {
        "fn": get_battery, "required": [],
        "desc": "Tell the battery percentage and charging state.", "args": {}},
    "media_control": {
        "fn": media_control, "required": ["action"],
        "desc": "Control music playback in Music or Spotify.",
        "args": {"action": "one of: play, pause, next, previous, now_playing"}},
    "play_music": {
        "fn": play_music, "required": ["query"],
        "desc": "Search the Music library and play a song.",
        "args": {"query": "song name or artist"}},
    "run_shortcut": {
        "fn": run_shortcut, "required": ["name"],
        "desc": "Run one of the user's Apple Shortcuts by name (for example to toggle Do Not Disturb).",
        "args": {"name": "shortcut name"}},
    "describe_screen": {
        "fn": describe_screen, "required": ["question"], "transcript_arg": "question",
        "desc": "Take a screenshot and answer a question about what is on the screen.",
        "args": {"question": "the user's question about the screen"}},
    "system_brightness": {
        "fn": system_brightness, "required": ["action"],
        "desc": "Change screen brightness.",
        "args": {"action": "one of: up, down", "steps": "number of steps, default 3"}},
    "ask_documents": {
        "fn": ask_documents, "required": ["question"], "transcript_arg": "question",
        "desc": "Answer a question from the user's own documents, notes or PDFs. "
                "Use after finding a file, or for the knowledge folder.",
        "args": {"question": "the user's question",
                 "path": "optional file path, or first/second/third"}},
    "find_file": {
        "fn": find_file, "required": ["query"],
        "desc": "Search for a PDF, text, or Markdown file in the user's home folder.",
        "args": {"query": "file name or words to search for",
                 "folder": "optional Documents, Downloads, Desktop, knowledge, or folder path",
                 "extension": "optional pdf, txt, or md"}},
    "add_note": {
        "fn": add_note, "required": [],
        "desc": "Save a note to the Notes app. If the user hasn't said the content yet, leave text out.",
        "args": {"text": "the note content in the user's words, without the words 'take a note'"}},
    "delete_note": {
        "fn": delete_note, "required": ["title"],
        "desc": "Delete a note.",
        "args": {"title": "part of the note title"}},
    "update_note": {
        "fn": update_note, "required": ["title", "text"],
        "desc": "Replace the text of an existing note.",
        "args": {"title": "part of the note title", "text": "new note text"}},
    "site_search": {
        "fn": site_search, "required": ["site", "query"],
        "desc": "Search inside a specific website (YouTube, Google, GitHub, Stack Overflow, Wikipedia, "
                "LinkedIn, Maps). Use for 'search X on YouTube' and 'open YouTube and search for X'.",
        "args": {"site": "website name", "query": "what to search for, in the user's words"}},
}

RULES = """TOOL RULES:
- The user's message starts with the current date and time. Convert relative dates and times ("tomorrow", "next Friday", "at 3 pm") into YYYY-MM-DD HH:MM in 24-hour local time.
- Never guess a missing day or time. If the user did not give one for schedule_event, return no actions and ask for it in the response field.
- For describe_screen and ask_documents, pass the user's question in their own words.
- If the user asks to find a file and answer a question about it, include find_file followed by ask_documents.
  In ask_documents, omit path so the file selected by find_file is used.
- If the user wants to open a website AND search on it, use ONLY site_search as a single action. Never add open_website, google_search or search_and_answer for the same request."""


def tools_prompt(start=8):
    blocks = []
    for i, (name, m) in enumerate(TOOLS.items(), start):
        args = ", ".join(f'"{k}": "<{v}>"' for k, v in m["args"].items())
        opt = [k for k in m["args"] if k not in m["required"]]
        note = f" (optional: {', '.join(opt)})" if opt else ""
        blocks.append(f"{i}. {name}\n   Purpose: {m['desc']}\n   Arguments: {{{args}}}{note}")
    blocks.append(RULES)
    return "\n\n".join(blocks)