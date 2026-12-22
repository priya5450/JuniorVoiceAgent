---
name: system
description: Control the Mac itself - volume, brightness, screenshots, apps, folders and Shortcuts.
risk: write
tools: [system_volume, system_brightness, take_screenshot, open_app, open_folder, run_shortcut]
triggers:
  - '\b(volume|sound|louder|quieter|mute|unmute|brightness|screenshot|shortcut)\b'
  - '\b(open|launch|start|quit)\b'
  - '\b(folder|downloads|desktop|documents|pictures|movies)\b'
examples:
  - turn the volume up
  - increase the brightness
  - open chrome
  - open my downloads folder
---
- open_app supports: Chrome, Safari, Finder, VS Code, Calculator, Terminal, Notes, Music, TextEdit.
- open_folder supports: Downloads, Desktop, Documents, Pictures, Movies, Music.
- Use open_app only for applications. google_search and site_search already open Chrome, so do not add open_app before them.
- If a requested application or folder is unsupported, say so in the response field. Do not invent alternatives.
