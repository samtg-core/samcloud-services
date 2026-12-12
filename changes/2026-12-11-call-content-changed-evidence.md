## 2026-12-11 — A refused call names the earlier call that holds its boundary

- When the seat-side identity store refuses a call with `CallContentChanged` (a durable call boundary already holds a different request digest), it logs one warning with the scope, work boundary and key, call boundary, the saved call key and both digests. The exception carries the same fields.
- The Hermes source (`HeldSource.bind`, `bind_stint`) logs one more line with the purpose, turn, API request and the bound row ids as runs (`5-7,9,58222-58223`).
- Identifiers only: no request content is logged. The saved key is the earlier call's `Idempotency-Key`, so it names that execution in the queue journal (`executions.client_key`).
- Why: hermes-obelisk refused a call this way at 04:16:26 UTC on 11 Dec (task 1931, MF7). Neither the store nor the logs could say which earlier call held the boundary, and compaction copies rows to new ids, so the request could not be rebuilt from `state.db`.
