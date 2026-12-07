## 2026-12-07 — Keep a pooled tool call on its parent’s named worker

- When a foreground turn uses a named replica and its tool requests the public offering containing that replica, the gateway assigns the tool to the parent's worker. A gateway restart also restores this assignment for queued dependencies from an older journal.
