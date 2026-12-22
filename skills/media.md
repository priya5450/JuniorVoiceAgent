---
name: media
description: Play, pause, skip and identify music in Music or Spotify.
risk: write
tools: [media_control, play_music]
triggers:
  - '\b(music|songs?|tracks?|playlist|spotify|apple music|now playing|playing)\b'
  - '^(please |can you |could you )?(play|pause|resume|skip|next|previous)( it)?[ .!?]*$'
  - '^(please |can you |could you )?play\b'
examples:
  - pause the music
  - next song
  - play shape of you
  - what song is this
---
- Use play_music when the user names a song or artist; use media_control for pause, resume, next, previous and "what is playing".
