## 2026-12-05 — our resident Ollama exclusive no longer keeps our own queued model out

- Task 1876. On Obelisk from 05:28 to 05:56 UTC the Qwen 4 BF16 exclusive
  (`qwen4:35b-a3b-bf16`, exclusive lease with no size) was resident and held
  the whole device. Our own lane models (native Splash workers, 61440 MB
  leases from the same service and agent) had queued registry leases at
  positions 1 and 2, and queued journal calls from 02:45. Each new BF16 eval
  case arrived as a new grant, placed after the lane calls, before Ollama's
  300 s keep-alive lapsed. BF16 kept starting new turns and never released,
  so the earlier lane calls waited behind later BF16 cases. The 1242 fence
  did not apply: it held back other models only when our native workers
  were the blockers, and our own Ollama-resident lease was excluded.
- The registry-head check now also counts the exact leases of our own
  models resident in the manager on that resource, which the resource
  handoff can free. The other refusals stay: our reservation the registry
  already granted (`reserved`), a foreign holder, an own lease we cannot
  name, unsettled debt. A foreign active exclusive now blocks a sized head
  too. For a sized head, an exclusive with no size frees nothing, because
  the registry does not subtract it from `available_memory_mb` (the live
  view read 131072 available beside our exclusive). Only our sized shared
  leases are added back. An exclusive with a size, or an unsized shared
  lease, is not proof, so no head is reported.
- With the head published, the arbiter starts no new BF16 turn placed after
  the lane's queued call. A BF16 turn already holding the device keeps its
  grant through every tool round. A BF16 call placed before the lane still
  starts.
- Once no turn holds the device, the capacity source starts the existing
  resource handoff (`Registry head waits on our residency; releasing it` in
  the log). "Holds" is the strict check: in-flight calls, active native
  work, held claims, or a granted turn. This needs a published head that is
  not itself resident, a resident model of ours on the resource, and no
  queued call of a resident model (or parked turn) placed before the head's
  call. After quiescence the handoff checks the same conditions again
  against a fresh registry view and finishes without unloading if they no
  longer hold. Otherwise it unloads BF16, confirms it is gone, and releases
  its exact lease. The head's lease ID is recorded as the contender. Our
  queued head lease and other queued or granted demand keep their registry
  places. There is no timer. A running handoff is not started again, and
  once nothing is resident there is nothing left to trigger it.
