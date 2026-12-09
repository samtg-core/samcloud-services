## 2026-12-10 — With engine slots, a head that cannot start no longer blocks calls that need no new memory

- When the parallel lane's head cannot start, the first later call that needs no new memory may pass it.
  That is a call that joins a worker an owner runs on while it has a free slot, or a call whose turn
  (or parked parent) already holds a slot on its worker. Its worker's permission still decides, and a
  worker no owner runs on also needs the pair permission.
- The head keeps first claim on new memory. A call that needs a new reservation still waits behind it,
  in order. A pass never joins a worker a parked turn may lend to its own tool or child (rule 3b). A call
  placed after a foreign registry head joins only a running worker.
- This applies with `slots_per_worker` above 1 only. At one slot nothing changes.
- Covers #251 review findings 3 (rv5, rv6) and the second half of 2 (rv7), and replays Obelisk's queue
  from 9 Dec (task 1931): pooled turns now join engine A past a vision call that cannot start.
