## 2026-12-10 — A turn's vision call runs beside an engine even when the turn was handed off first

- A vision call counts as its turn's own tool call when its `yield_grant_keys` name a live work-session
  turn of the same owner, whether or not a dependency continuation was written. A turn can be handed off
  (`capacity_changed`) between creating its vision grant and enqueuing the call. No continuation is
  written then, and the cold-vision-beside rule refused the call on every pass. A candidate that fails
  the capacity check is not skipped, so the call held the second lane and every pooled turn queued behind it.
- Measured on Obelisk on 9 Dec from 18:56 to 23:03 UTC. Vision's own reservation was granted at 18:56:32
  and expired unused every hour, and creative's, producer's and obelisk's turns waited up to 3.6 h.
- Only the cold-vision-beside rule reads the wider set (`Arbiter.own_tool_models`). The idle-release path
  keeps `dependency_models`, because it may retire workers other turns hold. The vision call still loads
  only on its own granted reservation, when the fresh cold fit has room.
