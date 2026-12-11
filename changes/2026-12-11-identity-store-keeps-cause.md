## 2026-12-11 — A seat's turn end survives a database error, and the error is reported

- The seat-side identity store (`ollama/inference_identity.py`) rolls back only while a transaction is open. When SQLite has already ended the transaction (for example on an I/O error), it logs that and raises the error that ended it, instead of raising "cannot rollback - no transaction is active".
- `finish_turn` retries once on a database error, so the turn-end yield, the only signal that a turn ended, is not dropped on a transient failure.
- Why: on Obelisk at 08:06:13 on 10 Dec (task 1931), hermes-obelisk's turn ended cleanly, but `finish_turn` failed and its ROLLBACK raised "cannot rollback", so no yield was queued. The turn's grant stayed the owner until its next call 2 h 24 min later. hermes-obelisk's log has 95 of these masked errors since 9 Dec 10:01 (2 in `finish_turn`), and 23 `disk I/O error`s.
- Carries #242 (`e77f0a2`): the terminal receipt is sent for a `partial` Hermes turn as well as a `failed` one, so I-1 ships from main.
