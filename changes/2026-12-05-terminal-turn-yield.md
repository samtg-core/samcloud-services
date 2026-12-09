## 2026-12-05 — A confirmed terminal turn can yield after its last model call returned tools

Ticket 1259 recorded a native turn that failed locally after a successful model
call returned tools. The owner can now send `terminal_turn: true` to the
keyed yield endpoint after observing native turn termination. The expected
call key fences delayed events, and running or uncertain executions still
drain before handoff. Clients can discover support via the
`terminal_turn_yield` capability. Existing lifecycle signals retain tool affinity.
