## 2026-12-10 — A turn handed off by capacity_changed may take an idle peer of its offering

- A `capacity_changed` handoff now releases the turn's worker, as a turn end does. The turn's last worker
  stays its first preference, so it returns to its cache when that worker is free. When that worker is
  busy and a peer of its offering is free, it pays a cold prefill on the peer instead of waiting.
- A turn parked on its own job (`external_wait`) still keeps its worker and its KV cache. `fair_share`
  and `head_wait` handoffs keep the worker as before.
- Measured on Obelisk on 9 Dec from 18:47 to 18:56 UTC (task 1931). The producer's turn, pinned to engine
  A, was handed off `capacity_changed` three times while engine B stood resident and idle.
