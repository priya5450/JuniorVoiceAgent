---
name: info
description: Quick facts from this Mac and the world - time, date, weather, battery and the morning briefing.
risk: read
tools: [tell_time, get_weather, get_battery, morning_briefing]
triggers:
  - '\b(weather|forecast|battery|briefing|brief me|time|date)\b'
  - '\b(what is my day|what does my day look like|what\x27s my day)\b'
examples:
  - what time is it
  - what's the weather in indore
  - give me my morning briefing
  - what's my battery
---
- morning_briefing is a spoken summary of calendar, weather and top news. Use it for "brief me", "morning briefing", "what does my day look like".
