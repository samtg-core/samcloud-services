## 2026-12-05 — a durable call asked to carry different content fails at once, not after five minutes

- Ticket 1259. At 15:03 UTC on 5 Dec, hermes-obelisk's stint key provider raised
  the identity store's `Conflict('persisted call boundary has different request
  content')` before any submission. The OpenAI SDK reported it as
  `APIConnectionError`, so Hermes retried it for five minutes (3 tries, then 5
  recovery cycles) and every retry refused in the same way.
- That raise is now `CallContentChanged`, a subclass of both `Conflict` and
  `LocalSourceRefused`. Every `except Conflict` still catches it. The queue
  provider's classifier treats it as a terminal local refusal, with code
  `queue_call_content_changed`. Other `Conflict`s, including the gateway's,
  are unchanged.
- `ollama/test_hermes_call_content_changed.py`.
