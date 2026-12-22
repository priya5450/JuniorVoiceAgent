"""Phase 3a: rules that code enforces, because a 3B model only 'usually' obeys.

Three guards, all pure functions (no audio, no Ollama, easy to test):

1. multi-step detection  - the regex router must not silently drop half of
                           "open safari and then open my pictures folder".
2. slot enforcement      - never create a calendar event from a guessed time.
3. chat detection        - plain questions are answered directly instead of
                           going through the tool planner (or a web search).
"""
import re

# ---------------------------------------------------------------- 1. multi-step
_VERBS = (r"open|launch|start|quit|play|pause|resume|skip|set|remind|take|turn|"
          r"increase|decrease|mute|unmute|search|find|google|look up|schedule|"
          r"delete|remove|cancel|add|tell|show|what|what's|give|check|read|call")
_SPLIT = re.compile(r"\b(?:and then|and also|and after that|then|after that|afterwards|and)\b", re.I)
_STEP = re.compile(rf"^(?:please |can you |could you |also )*(?:{_VERBS})\b", re.I)


def count_steps(command):
    """How many separate imperative clauses the sentence contains."""
    parts = [p.strip(" ,.") for p in _SPLIT.split(command)]
    return sum(1 for p in parts if p and _STEP.match(p))


def effective_actions(plan):
    """site_search legitimately covers 'open <site> and search <x>' (2 steps)."""
    return sum(2 if a["tool"] == "site_search" else 1 for a in plan.get("actions", []))


def drops_steps(command, plan):
    return count_steps(command) > effective_actions(plan)


# ---------------------------------------------------------------- 2. slots
_NUM = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
TIME_RE = re.compile(
    rf"\b(?:{_NUM}(?::\d{{2}})?\s*(?:am|pm|a\.m\.|p\.m\.)|\d{{1,2}}:\d{{2}}|noon|midnight|"
    rf"o'?clock|at\s+{_NUM}\b|in\s+\d+\s*(?:minutes?|mins?|hours?)|"
    rf"(?:this |tomorrow |in the )?(?:morning|afternoon|evening)|tonight)\b", re.I)
DAY_RE = re.compile(
    r"\b(?:today|tonight|tomorrow|day after tomorrow|monday|tuesday|wednesday|thursday|"
    r"friday|saturday|sunday|next (?:week|month)|this (?:week|weekend)|weekend|"
    r"\d{1,2}(?:st|nd|rd|th)|\d{1,2}[/-]\d{1,2}|january|february|march|april|may|june|"
    r"july|august|september|october|november|december)\b", re.I)


def enforce_slots(command, plan):
    """If a calendar tool was planned without the time/day the user actually
    said, replace the plan with a question. Returns the (possibly new) plan."""
    for a in (plan or {}).get("actions", []):
        tool = a["tool"]
        has_time, has_day = bool(TIME_RE.search(command)), bool(DAY_RE.search(command))
        if tool == "schedule_event" and not (has_time and has_day):
            if not has_time and not has_day:
                q = "Sure. What day and time should I schedule it for?"
            elif not has_time:
                q = "What time should I schedule it for?"
            else:
                q = "Which day should I schedule it for?"
            return {"actions": [], "response": q, "asked": "schedule_event"}
        if tool == "update_event" and not (has_time or has_day):
            return {"actions": [], "response": "What day or time should I move it to?",
                    "asked": "update_event"}
    return plan


# ---------------------------------------------------------------- 3. chat
CHAT_RE = re.compile(
    r"^(?:hey junior[, ]*|junior[, ]*|please |so |ok(?:ay)?[, ]*)?"
    r"(?:who|what|when|where|why|how|which|is|are|was|were|do|does|did|can|could|"
    r"would|will|should|tell me|explain|define|describe|hello|hi|hey|thanks|"
    r"thank you|good (?:morning|afternoon|evening|night)|i am|i'm)\b", re.I)


def looks_like_chat(command, selected_skills):
    """A question or small talk that no tool skill claimed."""
    return not selected_skills and bool(CHAT_RE.match(command.strip()))


def trim_to_sentence(text):
    """If generation was cut off mid-sentence, keep only complete sentences."""
    text = text.strip()
    if not text or text[-1] in ".!?":
        return text
    cut = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    return text[: cut + 1] if cut >= 5 else text


# ---------------------------------------------------------------- 4. dismissals
_DISMISS = re.compile(
    r"^(?:no|nope|nah|nothing|nothing else|no thanks|no thank you|that'?s all|that'?s it|"
    r"i'?m good|i'?m fine|never ?mind|all good|okay|alright|cool|great|fine)[.!?, ]*$", re.I)
_THANKS = re.compile(r"^(?:thanks|thank you|thanks a lot|thank you so much)[.!?, ]*$", re.I)


def dismissal(command):
    """None if this is a real request; otherwise what to say ('' = say nothing).
    Saves a 1-3 s LLM call on every 'No.' and stops the agent answering itself."""
    c = command.strip()
    if _THANKS.match(c):
        return "You're welcome."
    if _DISMISS.match(c):
        return ""
    return None