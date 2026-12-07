## 2026-12-07 — Order new inference turns against other services' device requests

An external job first in the registry queue can take the device once existing turns finish. A new turn on an old conversation grant is ordered by its waiting call. The gateway checks the registry again after draining, before releasing resident workers, so earlier work on those workers can still run. A sized request that already fits alongside the workers needs no handoff.
