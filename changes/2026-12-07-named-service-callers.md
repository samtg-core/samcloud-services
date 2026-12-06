## 2026-12-07 — A listed service can call the gateway on its own token

- `SC_ALLOWED_SERVICES` (comma-separated service ids, empty by default) admits those services' own tokens, which the `SC_REQUIRED_SCOPE` group gate refuses. On a 403, the middleware asks `/auth/verify` once more without a scope and admits a `service` token whose `owner_id` is listed. The result is cached like any other caller.
- An admitted service owns its queued calls under its service id. `/service-docs` lists the admitted services under `auth.also_admits_services`.
- For the explorer's text search (ticket 1238), which called slice's `/v1/embeddings` with a seat's header because its own token was out of scope. Slice sets `SC_ALLOWED_SERVICES=wafer-claude/explorer`.
