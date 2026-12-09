## 2026-12-05 — Report a failed foreground Hermes turn to the queue

For Hermes 0.21.6 seats using the queue provider, launch the stdio gateway with
`python -m ollama.hermes_queue_gateway` inside the existing stream holder.
The adapter observes the conversation loop's returned failure on the exact
turn the native facade admitted. This includes the local refusal on ticket
1259, which bypassed the ordinary post-LLM hook. The seat records only IDs
and the terminal flag in its durable outbox. It sends the receipt when the
gateway advertises `terminal_turn_yield`. The pre-existing holder-exit path
continues to handle a child that dies. The stock gateway entry remains the
rollback.
