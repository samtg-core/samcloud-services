## 2026-12-18 — Retry the Hermes terminal receipt after a temporary SQLite failure

- When a failed or partial turn ends, retry its terminal receipt once on a fresh connection after a SQLite operational error. Keep the original session and turn identifiers. The retry never invokes the model or a tool.
- If both writes fail, log the failure and preserve the native result. A client rollout is needed for existing seats.
