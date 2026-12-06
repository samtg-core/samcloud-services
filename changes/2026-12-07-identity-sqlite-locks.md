## 2026-12-07 — Preserve SQLite writer locks when a Hermes client reopens its identity store

- Check existing database permissions with `lstat`. Closing a separately opened descriptor could release another SQLite connection’s writer lock in the same process.
- Publish a closed, private database file atomically on first use. Existing databases retain their durable call keys.
