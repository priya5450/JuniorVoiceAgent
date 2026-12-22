---
name: tasks
description: Reminders, timers and notes (create, update, delete).
risk: destructive
tools: [add_reminder, update_reminder, delete_reminder, set_timer, add_note, update_note, delete_note]
triggers:
  - '\b(remind|reminders?|timers?|notes?|note down|write down)\b'
examples:
  - remind me to call mom at 6 pm
  - set a timer for 10 minutes
  - take a note buy milk
  - delete the note shopping
---
- "remind me" always means add_reminder, never a calendar event.
- Convert relative times into YYYY-MM-DD HH:MM in 24-hour local time using the date at the top of the message.
- For add_note, pass the note content in the user's words without the words "take a note". If the user has not said the content yet, leave text out.
