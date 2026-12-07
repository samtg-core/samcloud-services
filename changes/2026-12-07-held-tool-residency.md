## 2026-12-07 — Retain a native worker during an external tool wait

- A native worker's keep-alive checks its own held turn, including a turn parked between calls. Expiration alone no longer unloads the model. Explicit resource handoff and lease or process failure still run through their existing checks.
