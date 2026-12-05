## 2026-12-05 — a granted reservation keeps its place while the host frees memory

- Ticket 1242, task 1852. On Obelisk at 00:32:06 UTC, BF16 was granted the
  whole device. At 00:32:53 the gateway gave the grant back with
  `Released unused cold reservation ... required_mb=108544
  physical_usable_mb=107860 registry_available_mb=131072`: 684 MB short.
  It queued again at 00:33:44 behind two leases that had asked after it.
- The regression came in with a92e3f5 (25 Nov, samcloud #1145). It had two
  parts. The first was a host check before staging, which kept demand out
  of the registry queue entirely while the host read short. The second was
  `release_unused`, which gave a promoted reservation back. Each cost a
  waiting call its place in a queue that is first come, first served for
  every consumer.
- Demand now stages in the registry whatever the host reads now. A place in
  line holds no bytes.
- A granted reservation that the host has not freed room for yet keeps its
  grant and waits. It logs `Holding granted reservation until host memory
  frees` once, and its callers read "waiting for memory: needs N MB this
  host has not freed yet; the model keeps its place in the resource queue
  while it waits". The lease's TTL bounds the wait. The fix for memory held
  outside any lease is to put that memory on a lease (task 1852).
- `InitialReservations.release_unused` is removed.
