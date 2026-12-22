---
name: documents
description: Find a file on this Mac and answer questions from the user's own documents, notes or PDFs.
risk: read
tools: [find_file, ask_documents]
triggers:
  - '\b(files?|pdfs?|documents?|docs?|markdown|txt|resume|knowledge|paper|report)\b'
triggers_if_file_selected:
  - '\b(it|that|this|them)\b'
  - '\b(first|second|third|1st|2nd|3rd)\b'
examples:
  - find resume pdf
  - find the resume pdf and tell me what is in it
  - summarize it
  - use the second one
---
- If the user asks to find a file and answer a question about it, include find_file followed by ask_documents. In ask_documents, omit path so the file selected by find_file is used.
- For ask_documents, pass the user's question in their own words.
