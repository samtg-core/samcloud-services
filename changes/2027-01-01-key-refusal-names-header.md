## 2027-01-01 — The missing-key refusal says what to send

- The 428 `idempotency_key_required` now names the request header it reads, says to reuse one value per job, and links to the queue page (samcloud #1614). Code and status are unchanged.
- The openapi lists `Idempotency-Key` on the six queued routes, and `/service-docs` lists it for transcription.
