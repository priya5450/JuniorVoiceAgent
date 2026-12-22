---
name: web
description: Open websites, search Google or a site, and research a question online.
risk: read
tools: [open_website, google_search, site_search, search_and_answer]
triggers:
  - '\b(search|google|look up|lookup|research|latest|news|online|web|website|browse)\b'
  - '\b(current|currently|price|prices|score|scores|stock|stocks|trending|breaking|who won)\b'
  - '\b(youtube|gmail|github|gitlab|chatgpt|linkedin|stack ?overflow|wikipedia|maps)\b'
examples:
  - search python tutorials on youtube
  - open github
  - search the web for the latest ai news
  - google best laptops
---
- open_website supports: YouTube, Google, Gmail, GitHub, GitLab, ChatGPT, LinkedIn, Stack Overflow.
- If the user wants to open a website AND search on it, use ONLY site_search as a single action. Never add open_website, google_search or search_and_answer for the same request.
- google_search: only when the user wants to SEE Google results ("google it", "search google for").
- search_and_answer: when the user wants information researched and explained, or asks for current information from the web.
- A normal factual question that you can answer directly needs NO tool: return an empty actions list and answer in the response field. Do not open Chrome for a question.