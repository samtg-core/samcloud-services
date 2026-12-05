## 2026-12-05 — a reasoning-only cut-off no longer conflicts with its own first call

- Ticket 1259, after the 1475035 overlay was rolled to `cont-hermes-obelisk`.
  At 15:03 UTC a turn's first call ran to the output cap with reasoning only
  and no text. Hermes then appended just the "continue" nudge, and
  `_merge_consecutive_users` folded it into the persisted prompt row before
  the request. That row kept its `_row_id`, so the held source looked fully
  persisted and reused the truncated call's `rows:` boundary with a different
  body. `IdentityStore.bind` raised `Conflict('persisted call boundary has
  different request content')`, which reached Hermes as a retryable
  "Connection error".
- For an exact foreground API request, a persisted row that carries Hermes's
  `_merged_turn_prefix` now enters the call boundary as its content digest.
  The boundary is scoped to turn and API request, the same as a marked
  continuation. Calls with no merged row keep their `rows:` boundary.
- `ollama/test_hermes_length_continuation.py` gains the folded-nudge replay.
  Without the change it fails with the production `Conflict`.
