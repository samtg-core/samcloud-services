## 2026-12-08 — Send the terminal queue receipt for a partial Hermes turn too

- `ollama.hermes_queue_gateway` now records the terminal receipt when the conversation loop returns `partial` as well as `failed`. Hermes' truncated-tool-call refusal returns `{'completed': False, 'partial': True}` around `finalize_turn`, so neither the post-LLM hook nor the failure receipt saw it. On 7 Dec such a turn held an Obelisk worker from 13:37 to 19:49 UTC (ticket 1271). A completed return still leaves the hook path to yield.
