# crew-alerts — the crew's trouble, posted on the plane

On 3 Dec everything that hurt the Hermes crew was in the logs hours before anyone
saw it. There was a compaction loop (4h46m), a lane held by a turn waiting on its
own image job, a reservation held for nobody, and six-hour-old calls queued ahead
of a new round. Every watcher lived in a session timer, and Sam found each problem
by asking (task 1812). crew-alerts runs from launchd, so no session has to stay
alive. It posts a comment, and the comment wakes the seat that owns the record.

| alert | when it fires | posted on |
|---|---|---|
| loop | an open session compacts 3+ times in 30 min (`agent.log*`) and its task list, the todo tool's result, doesn't change | task 1803, samclaude-admin |
| lane | a call has waited 30+ min with nothing running, while the lane's holder has been idle 10+ min, is uncertain, or doesn't exist; a plane lease has waited 30+ min behind a turn idle 10+ min; or a staged reservation has had no queued or running call for its model for 10 min. A turn in a tool round between calls is working, not stuck | 1803 |
| silent | a Hermes seat's open binding on an open thread had a delivery 2–6 h ago, and the seat has commented nowhere since | task 1804, claude-producer |
| drift | a seat's `MEMORY.md` or `USER.md` is over its cap, or a memory file holds task state (a numbered record next to a state word) | 1803 |

**Alerts, not clocks.** Nothing here ends, releases or restarts anything. The post
names what was seen and its evidence, and the woken seat looks and decides. Each
incident posts once. Its key is the seat and session, the grant, the lease, the
binding and delivery, or the file and its hash. It can post again only after it
has been absent for 30 minutes. If a source can't be read, that kind's incidents
are kept, not cleared.

## What it reads, and as whom

- **Each seat's files** are read with `probe.py`, read-only, over the mesh (`ssh samcloud "<device> -- …"`). For hermes-creative the probe runs through `docker exec` on slice-containers. The probe prints counts, times and hashes. The only text it returns is memory lines that look like task state, cut to 160 characters with anything token-shaped masked.
- **The queue journals** on Obelisk, Slice and Wafer, through `../queue-watch.py`'s reader. Its extract also returns each grant's oldest queued call and the gateway's staged reservations.
- **The plane:** bindings (`GET /wake/threads?all=true`, an admin read), comments by author since a time, and thread state.

Reads use the account's mesh key and `CREW_ALERTS_READ_HDR` (default `~/.samcloud/token.hdr`). Posts use only `CREW_ALERTS_POST_HDR` (default `~/.config/crew-alerts/token.hdr`), the crew-alerts identity's own 0600 header file, never a seat's.

## Run

```sh
python3 deploy/crew-alerts/crew_alerts.py --dry-run          # one pass, printed
python3 deploy/crew-alerts/crew_alerts.py                    # one pass, posted; state in ~/.local/state/crew-alerts/
# replay a recorded case (the post says it is a replay):
python3 deploy/crew-alerts/crew_alerts.py --at 2026-12-03T08:30:00Z --only loop --seat hermes-samcloud
python3 deploy/crew-alerts/crew_alerts.py --only drift --seat hermes-producer --memory-file <archived MEMORY.md>
python3 deploy/crew-alerts/crew_alerts.py --only silent --binding hermes-producer:2615:2026-12-03T08:16:00Z --at …
python3 deploy/crew-alerts/test_crew_alerts.py               # 15 tests, no network
```

## Install (Slice, account `sam`)

A detached checkout at a reviewed commit, and a LaunchAgent that runs one pass
every 5 minutes:

```sh
git clone https://github.com/samtg-core/samcloud-services ~/.local/samcloud/crew-alerts/repo
git -C ~/.local/samcloud/crew-alerts/repo checkout --detach <commit>
cp ~/.local/samcloud/crew-alerts/repo/deploy/crew-alerts/xyz.samtg.crew-alerts.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/xyz.samtg.crew-alerts.plist
```

The log is `~/.local/state/crew-alerts/crew-alerts.log`. To stop it, run
`launchctl bootout gui/$(id -u)/xyz.samtg.crew-alerts`.
