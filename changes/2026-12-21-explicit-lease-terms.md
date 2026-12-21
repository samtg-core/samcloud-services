## 2026-12-21 — Keep existing gateway leases compatible with optional registry timing

- The gateway now requests its previous total explicitly when the caller supplies only a heartbeat interval. Its residency journal requires a positive total. Existing requests that set their own total keep it.
- Deploy this client before switching the registry to optional lease timing. Queue order, renewal, worker release and operator permissions stay unchanged.
