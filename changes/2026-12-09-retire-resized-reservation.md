## 2026-12-09 — A restart with a new engine size no longer strands the old reservation

- When a gateway restarts with a changed size for a model (Obelisk's engines went from 60 to 46 GiB this morning), a saved queued or reserved row from before the restart no longer blocks the model. The store retires that exact lease once the model's own provider check confirms the engine is not running, then queues the new size. Before, every new request raised "reservation dimensions changed", and the engine stayed unloaded until the row was retired by hand (task 1925, engine B, 9 Dec 09:31 UTC).
- Only a row the provider never took is retired this way. A handed-off, unknown or retiring row still needs explicit reconciliation, as do models with no bound provider check.
- No config change. To roll back, deploy the previous commit.
