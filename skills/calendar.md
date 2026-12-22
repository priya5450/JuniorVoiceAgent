---
name: calendar
description: Read, create, move and delete calendar events and meetings.
risk: destructive
tools: [get_calendar, schedule_event, update_event, delete_event]
triggers:
  - '\b(calendar|agenda|meetings?|events?|appointments?|schedule|reschedule)\b'
examples:
  - what's on my calendar tomorrow
  - schedule a design review tomorrow at 3:30 pm
  - move my meeting with Rahul to Friday
  - cancel my 3 pm meeting
---
- The user's message starts with the current date and time. Convert relative dates and times ("tomorrow", "next Friday", "at 3 pm") into YYYY-MM-DD HH:MM in 24-hour local time.
- Never guess a missing day or time. If the user did not give one for schedule_event, return no actions and ask for it in the response field.
- NOT for reminders: if the user says "remind me", that is not a calendar event.
