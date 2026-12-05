## 2026-12-05 — a resident exclusive model keeps its own budget under capacity_parallel

- Ticket 1242. With `capacity_parallel` on, the resident check compared
  device use against the sum of this service's shared claims. An exclusive
  holder has no shared claims, so its budget was 0. It published
  `unavailable / device_usage_exceeds_reservation`, and its next call never
  dispatched. On Obelisk on 4 Dec, BF16 ran 73 s of work in each cycle of
  7 minutes or more, idling until the 300 s unload.
- An exclusive model now uses its exclusive coverage as its budget. Device
  use above that budget, or a second active lease, still withdraws it.
