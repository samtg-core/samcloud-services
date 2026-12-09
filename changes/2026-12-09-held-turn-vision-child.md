## 2026-12-09 — A held turn's vision call runs while the other engine's turn holds its worker

- On a capacity-parallel host, a turn that calls a tool on another model (vision) now has that call run at once, in the turn's own place, while the other worker's turn carries on. Before, the call waited until the other turn handed off. On Obelisk (9 Dec, 09:52–10:06 UTC, task 1925), Creative's vision call waited 829 s while its own engine B sat idle, and two calls pinned to B waited 22 min behind it.
- The turn still holds its own worker for the length of the tool call, and gets it back as soon as the call returns. No other turn takes it in between.
- The capacity source lets a native engine run beside a vision model that is already resident on its own lease. A cold vision model, or any other resident model, still needs the stricter pair rule.
- No config change. To roll back, deploy the previous commit.
