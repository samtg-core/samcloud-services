## 2026-12-07 — Return the worker to its turn after same-worker tool calls

- When another worker remains occupied, a completed same-worker dependency hands its slot back before a later conversation can borrow it. The next inference still checks capacity. A terminal turn yield releases the worker for waiting work.
