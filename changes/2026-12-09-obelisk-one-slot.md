## 2026-12-09 — Obelisk runs one call per Splash engine again

- Obelisk's Splash engines are back to 46G with one call each: no `slots_per_worker`, and no `--max-concurrent-requests` in the command. The 4-slot trial produced about half the output tokens per minute (doc 1222).
- The host-config test pins one slot on Obelisk and slice.
