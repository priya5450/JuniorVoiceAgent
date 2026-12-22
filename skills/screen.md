---
name: screen
description: Look at the screen and answer questions about what is on it.
risk: read
tools: [describe_screen]
triggers:
  - '\b(on|of) (my|the) screen\b'
  - '\bwhat am i looking at\b'
  - '\b(look at|describe) (my|the) screen\b'
examples:
  - what's on my screen
  - describe my screen
---
- Pass the user's question about the screen in their own words.
