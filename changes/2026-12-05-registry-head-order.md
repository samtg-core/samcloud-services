## 2026-12-05 — a later turn does not start past our model that is first in the registry queue

- Ticket 1242. On Obelisk the Qwen 4 BF16 exclusive for eval E1 was first in
  the registry queue from 03:33:34 UTC. Lane B's worker (dflash2-128k-b) held a
  lease granted at 03:30:52 and rolled it over at 04:15:56. Later lane-B turns
  kept starting: hermes-creative's grant, journal order 6929, started at
  04:46:21, while E1's grant was order 6912. The worker was never idle with no
  turn held, so `release_idle_for_blocked_demand` never freed the device.
  `head_wait_seconds` has been off on Obelisk since aae2a3d (the 4 Dec
  deadlock), so nothing bounded the passing.
- Each refresh, the capacity source now checks the registry queue. If first
  place belongs to one of our models whose reservation is still queued, and
  the only leases in its way are our own native workers' (resident or
  mid-turn), it tells the arbiter (`Registry head resource=… model=…` in the
  log). Otherwise it tells the arbiter nothing.
- While that holds, the arbiter starts no other model's turn placed after
  that model's queued call. The rule is journal order only: there is no
  priority exception and no timer. A turn placed before it still starts. A
  running turn keeps its grant through every tool round and finishes. At its
  end nothing holds the device, the existing idle release frees the worker,
  and the registry grants the head.
- No hint is given while any of our reservations is granted but unused, or
  while a blocker the idle release cannot free stands in the way: a foreign
  holder, our own Ollama-resident model, or an expired-but-unsettled HOLD in
  the registry's `unsettled` list. Any such debt blocks a whole-device head
  until it settles. A sized head is still reported when the debt is shared and
  sized, because `available_memory_mb` already charges it; exclusive or
  malformed debt blocks a sized head too. That is the shape of the aae2a3d
  deadlock, where the arbiter refused a reservation the registry had already
  granted.
