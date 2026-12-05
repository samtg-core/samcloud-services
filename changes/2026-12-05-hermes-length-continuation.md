## 2026-12-05 — a Hermes length continuation is submitted instead of refused as a "Connection error"

- Ticket 1259. On 5 Dec at 14:03 UTC hermes-obelisk's reply to an API call
  stopped at the 16,384-token output cap. Hermes continued it the usual way:
  it appended the cut-off assistant text and a "continue" user nudge, marked
  `_length_continuation_fragment` / `_length_continuation_nudge`, and asked
  again. Neither row is in SessionDB while the continuation runs, so
  `HeldSource.capture` refused the transcript, `detached_source` refused a
  foreground turn, and the stint key provider raised `no owning foreground
  source is bound for a stint` on every later attempt. The OpenAI SDK reports
  a transport exception as `APIConnectionError`, so Hermes retried it 18 times
  over five minutes, then ended the turn without a reply. Nothing reached
  Obelisk after 14:03:42.
- `HeldSource.capture` now accepts those marked, unpersisted rows, only for a
  `main` call with a turn id and an API request id. Their content goes into
  the call boundary (`continuation:`, scoped to turn and API request), so a
  continuation is its own call in the same stint, and Hermes's retry of the
  same request reattaches to it. A call whose rows are all persisted keeps
  its `rows:` boundary, so no existing key changes. Any other unpersisted row
  still refuses before submission.
- `ollama/test_hermes_length_continuation.py` replays the turn through the
  plugin's own hooks, execution middleware and key provider. Without the
  change, four of its five tests fail with the production error.
