## 2026-12-09 — A held turn's vision call can load a cold vision model beside the engines

- The vision model unloads after 5 minutes idle, as before. When a turn's vision call finds it cold, the call now loads it beside both engines, if the ordinary cold-capacity check (registry and physical) says it fits. Before, a cold vision model meant waiting for the other engine's turn to hand off, as long as 14 minutes on Obelisk (task 1925).
- There is no standing lease. The vision model leases on the call and gives the lease back on its cooldown.
- No config change. To roll back, deploy the previous commit.
