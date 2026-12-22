# Junior

A local, voice-controlled Mac assistant named Junior, built with Python, Ollama, MLX Whisper,
AppleScript, and Tkinter.

Junior listens through the microphone, transcribes speech locally, uses a
local Ollama model to choose an action, and speaks the result through macOS
text-to-speech.

> Current status: the project is designed for Apple Silicon macOS. Several
> tools use macOS applications and commands, so Windows and Linux require
> platform-specific replacements.

## Features

- Continuous voice listening with silence detection
- Local speech-to-text with MLX Whisper
- Local action planning with Ollama
- Spoken responses and a compact bottom-right status UI
- Fast deterministic routing for common commands
- File search followed by local RAG answers
- Calendar events, reminders, notes, timers, and brightness/volume control
- Music playback, web search, weather, news, and screen understanding

## Project structure

```text
Junior/
├── voice_agent.py  # Voice loop, STT, planner, routing, and tool execution
├── junior_tools.py # Tool implementations and tool registry
├── ui.py           # Tkinter status window and conversation log
├── README.md
└── .gitignore
```

## Requirements

- Apple Silicon Mac
- macOS
- Python 3.11 or newer
- Ollama
- A microphone
- Internet access for model downloads and online search/weather/news

The current Whisper model is:

```text
mlx-community/whisper-small-mlx
```

The current planning model is:

```text
qwen2.5:3b
```

The current RAG embedding model is:

```text
nomic-embed-text
```

The screen-understanding model is:

```text
qwen2.5vl:3b
```

## Installation

Clone the repository and enter the project folder:

```bash
git clone <your-github-repository-url>
cd VoiceAgent
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the Python dependencies:

```bash
pip install \
  mlx-whisper \
  numpy \
  requests \
  sounddevice \
  scipy \
  beautifulsoup4 \
  ddgs \
  pypdf
```

Install Ollama from `https://ollama.com`, start it, and pull the models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
ollama pull qwen2.5vl:3b
```

The vision model is optional. It is only needed for `describe_screen`.

## Optional macOS tools

Calendar reading uses an optional command-line utility:

```bash
brew install ical-buddy
```

`ical-buddy` improves calendar reading. The Calendar AppleScript fallback is
also available.

If Tkinter is missing from the Python installation:

```bash
brew install python-tk@3.14
```

## macOS permissions

When macOS asks, allow the process that launches Python—normally Terminal:

1. **Microphone**
   - System Settings → Privacy & Security → Microphone

2. **Automation**
   - Allow Terminal to control Calendar, Reminders, Notes, Music, and Spotify.

3. **Accessibility**
   - Required for brightness control through System Events.

4. **Screen Recording**
   - Required for screen understanding.

Full Disk Access is not normally required.

## Run

Start Ollama, activate the virtual environment, and run:

```bash
source venv/bin/activate
python voice_agent.py
```

The app opens a compact status window at the bottom-right. If Tkinter is not
available, the agent falls back to console mode.

## Example commands

### Apps and web

- “Open Chrome”
- “Open YouTube”
- “Search for AI agent frameworks”
- “Search for Python tutorials on YouTube”

### Calendar

- “Schedule a meeting today at 12 PM”
- “Move my meeting to 3 PM”
- “Delete my meeting at 12 PM”
- “What is on my calendar?”

### Reminders and notes

- “Remind me to call Priya tomorrow at 5 PM”
- “Update my reminder”
- “Delete that reminder”
- “Create a note”
- “Update my note”
- “Delete my note”

### Files and RAG

- “Find my resume PDF”
- “Search for a resume PDF and tell me what is inside”
- “Find the first handbook PDF”
- “Summarize the selected document”

File search currently:

- Searches the user's home folder recursively
- Supports `.pdf`, `.txt`, and `.md`
- Supports Documents, Downloads, Desktop, and the knowledge folder
- Returns up to ten matches
- Allows `first`, `second`, or `third` selection

RAG uses the selected file path, creates embeddings, finds relevant chunks,
and answers using only that file's content.

The knowledge folder is:

```text
~/VoiceAgent/knowledge
```

### System control

- “Turn the volume up”
- “Turn the volume down”
- “Mute”
- “Set volume to 50 percent”
- “Increase brightness”
- “Decrease brightness”
- “Set a timer for 10 minutes”

### Music

- “Play music”
- “Play Shape of You”
- “Pause”
- “Next song”
- “Previous song”
- “What is playing?”

### Other

- “What is the time?”
- “Take a screenshot”
- “What is on my screen?”
- “Give me my morning briefing”
- “What is the weather?”

## Tool categories

The tool registry in `junior_tools.py` contains:

- App and website controls
- Web search and web research
- Calendar create/update/delete/read
- Reminder create/update/delete
- Note create/update/delete
- File search and document RAG
- Timer
- Weather and news briefing
- Volume and brightness
- Music playback
- Battery status
- Apple Shortcuts
- Screen understanding
- Local document Q&A

## How it works

1. `voice_agent.py` captures microphone audio.
2. Voice activity detection finds speech and silence.
3. MLX Whisper converts the audio to text.
4. A fast route handles common commands.
5. Ollama selects a tool and arguments for other commands.
6. `junior_tools.py` executes the selected tool.
7. The result is spoken and added to the UI conversation log.

The UI is kept in `ui.py`, while tool implementations remain in
`junior_tools.py`.

## Configuration

Main settings are at the top of the modules:

- `OLLAMA_MODEL` in `voice_agent.py`
- `MODEL` for MLX Whisper
- `OLLAMA_BASE`, `VISION_MODEL`, `EMBED_MODEL`, `KB_DIR`, and `HOME_CITY`
  in `junior_tools.py`

The voice used by macOS `say` is currently `Daniel`.

## GitHub setup

After creating a repository on GitHub:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin <your-github-repository-url>
git push -u origin main
```

The virtual environment, Python cache files, environment files, and generated
RAG cache files are excluded by `.gitignore`.

## Evaluation

The repository includes a 50-case evaluation set:

```text
eval_set.jsonl
evaluate.py
```

Run offline fast-route, context, and mocked execution cases:

```bash
venv/bin/python evaluate.py
```

Run the Ollama planner cases too:

```bash
venv/bin/python evaluate.py --planner
```

Useful filters:

```bash
venv/bin/python evaluate.py --layer fast_route
venv/bin/python evaluate.py --category file_rag
venv/bin/python evaluate.py --limit 10
venv/bin/python evaluate.py --output eval_report.json
```

The report contains pass rates, tool/argument accuracy, latency percentiles,
failed cases, and results grouped by layer and category.

## Current limitations

- Mac-specific tools use AppleScript and macOS command-line utilities.
- MLX Whisper is Apple Silicon/macOS-specific.
- File search currently matches filenames, not file contents.
- RAG is used after a file has been selected.
- Search is limited to the user's home folder for safety.
- The agent expects Ollama to be running on `localhost:11434`.

## Safety

The agent can modify Calendar, Reminders, Notes, system volume, and brightness.
Destructive calendar, reminder, and note operations ask for confirmation.

Do not commit personal documents, API keys, environment files, or generated
RAG caches.
