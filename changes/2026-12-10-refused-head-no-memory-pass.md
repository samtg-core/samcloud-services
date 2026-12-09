## 2026-12-10 — With engine slots, a head the capacity check refuses no longer blocks calls that need no new memory

- When the capacity check refuses the parallel lane's head (its pair permission, or a pin to a cold
  worker), the first later call that needs no new memory may pass it. That is a call that joins a worker
  an owner runs on while it has a free slot, or a call whose turn (or parked parent) already holds a slot
  on its worker. Its worker's permission still decides, and a worker no owner runs on also needs the pair
  permission.
- The head keeps first claim on new memory. A call that needs a new reservation still waits behind it.
- Nothing passes while the device must drain: an aged head (ticket 1242), our own registry-first head
  (ticket 1876), or a foreign lease queued at the registry. A held head is never overtaken.
- A pass skips a worker only while it could be lent now, that is while its only slot holder is a turn
  parked on its own tool or its own dependency child.
- This applies with `slots_per_worker` above 1 only. At one slot nothing changes.
- Covers #251 review finding 3 (rv5, rv6). rv7, a foreign lease that does not fit, keeps the drain, as
  decided on the #258 review. Replays Obelisk's queue from 9 Dec (task 1931).
