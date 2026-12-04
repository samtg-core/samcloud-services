## 2026-12-04 — the queue reserves an embed model at the size its loader asks for

- Ticket 1251. Queued embeddings (PR 205) went live on Slice at 8a35a70 at
  22:27 UTC. The first call fenced gpu-0. The capacity source staged
  `siglip-so400m-patch14-384` at 4000 MB: an embed model fell through to
  `ollama.memory_estimate_mb`, which guesses from the name. `load_embed_model`
  then reserved the `EMBED_MODELS` size of 4096 MB.
  `InferenceReservations._reserve` refused the changed dimensions with
  `Conflict`, and execution `b31ad12c…` went uncertain at 22:28:07. No embed
  child had started.
- The capacity source now sizes an embed model from the catalogue, as it
  already did for whisper. An explicit `reservation_mb` can still raise the
  size on both sides of the handoff.
- Test: `test_inference_capacity_source …test_cold_embed_fit_matches_loader_and_respects_larger_budget`.
  It fails on 8a35a70, because the source reads the name guess.
