## 2026-12-10 — Obelisk runs 4 calls per Splash engine

- Obelisk's Splash engines get `--max-concurrent-requests 4` again, and the queue sets `slots_per_worker: 4`, at 46G with 47,104 MiB reservations. These are #253's values, restored from it byte for byte.
- Why: the 10 Dec overnight A/B on #257–#259 (task 1931, doc 1222). 4 slots ran 6,362 output tok/min, with seat wait p95 of 15–31 s and 5.2% of the time queued with nothing running. One slot ran 2,285 tok/min at half the demand, with seat wait p95 of 4–14 min and 25.2% queued with nothing running. Twice a seat waited more than 15 minutes while a turn held an engine between its own calls.
- The host-config test pins 4 slots on Obelisk's Splash engines and 1 on everything else.
