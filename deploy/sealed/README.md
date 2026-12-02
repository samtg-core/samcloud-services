# Deploying a sealed gateway (Slice, Obelisk, Wafer)

Slice, Obelisk and Wafer do not run the gateway from a deploy clone. Each one
runs a **sealed composition** under launchd. A composition is a directory with
these parts:

- `gateway.py`, the launcher. It holds `POLICY` and `PINS`.
- `fixed_gateway.py`, the startup profile. It holds `SOURCE` and `PINS`.
- Pinned JSON configuration (`queue.json`, worker configs and so on).
- A source checkout that sits detached at one commit, with every tracked file
  read-only and singly linked.

The launcher will not start if any pinned file, any source file or the runtime
differs from its recorded size and SHA-256. That check is the reason a change
goes to these hosts as a new composition and never as an edit in place.

`deploy/rollout.sh` still deploys the hosts that run from a deploy clone.

## One command per host

```sh
cd ~/code/samcloud-services && git pull           # a working checkout, never a host's copy
deploy/sealed/deploy-host.sh obelisk <commit>             # stage and verify only
deploy/sealed/deploy-host.sh obelisk <commit> --restart   # then switch and restart
```

Each `<host>` has a directory, `deploy/hosts/<host>/`, which holds:

- `host.env`. It names the mesh device, the launchd run script, the
  qualification directory, the public URL and `CONFIGS`, the list of JSON files
  this repo owns for that host.
- Optionally `LAUNCHER`, a launcher template in the same directory. It
  replaces the composition's `gateway.py`; see "Slice runs the plain launcher".
- One file for each name in `CONFIGS`. It replaces the same-named pinned file
  of the live composition, so **a host configuration change is a reviewed
  commit here**.

A pinned file that `CONFIGS` does not list is carried over from the live
composition unchanged.

Staging changes nothing that is live. In order, it:

1. reads the live composition and its commit from the run script's `exec` line
   and the launcher's `POLICY`;
2. ships a git bundle of `<commit>`, excluding what the live commit already
   has, through `ssh samcloud "<device> -- …"`. The bundle goes in 100 kB
   base64 argument chunks and is checked by SHA-256. Nothing is sent on stdin,
   because the mesh hop does not pass stdin through;
3. makes a fresh read-only source checkout, `sealed-source-<short>`, with
   `stage-source.sh`;
4. seals a new composition, `sealed-gateway-<short>-<config hash>`, with
   `reseal.py`, which regenerates the source listings, repoints `SOURCE` and
   `POLICY` and re-pins every hash;
5. runs the launcher's own `--inspect`. That builds the full composition from
   the new code without reading a credential or opening a listener. The run
   stops if `--inspect` does not report the new commit.

`--restart` first prints the rollback command. It then:

- copies the run script to `<run script>.bak-<UTC stamp>-pre-<short>`;
- repoints the `exec` line;
- sends TERM to the running gateway, and launchd's KeepAlive starts the new one;
- waits up to five minutes for `/status` to report the new `loaded_commit`.

To roll back, copy the backup over the run script and TERM the new gateway. The
deploy prints that exact command.

## Hosts

| host | launchd job | run script |
|---|---|---|
| slice | LaunchDaemon `com.samcloud.cs-model-service` (UserName claude-services) | `~claude-services/.local/bin/cs-model-service-run.sh` |
| obelisk | LaunchAgent `com.samcloud.obelisk-model-service` | `~obelisk-services/.local/bin/obelisk-model-service-run` |
| wafer | LaunchDaemon `com.samcloud.model-service` | `~wafer-services/.local/bin/start-model-service.sh` |

## Why the files are what they are

- Neither host sets `stint_policy.idle_grace_seconds`. A turn keeps its place
  across the gaps it spends on tools, compaction and its own jobs until it
  calls again or yields: no clock on work in use (Sam, ticket 1206, 2 Dec
  2026). It was 300; a 300 s timer turned a turn waiting on its own job into
  a slow success instead of a visible deadlock, and a long tool lost its turn.
- Obelisk serves `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` with an 8192 MB
  reservation, so seats running on Obelisk read images there too. The gateway
  starts `mlx_vlm.server` from `~/code/mlx-vlm-server/.venv` when it is needed.
- On Obelisk, `ordinary-queue.json` is kept identical to `queue.json`. On
  Slice, `ordinary-queue.json` is what the plain launcher serves: every Slice
  model except the 235B, which only the EXO coordinator serves. Slice's
  `queue.json` is the EXO launcher's file and is not deployed.

## Slice runs the plain launcher

Slice's `host.env` sets `LAUNCHER=gateway.py`, so a Slice deploy seals
`deploy/hosts/slice/gateway.py` in place of the composition's launcher. That
launcher starts the ordinary `QueueStartup` from `ordinary-queue.json`: same
journal, same durable reservation store (`initial-reservations.sqlite` beside
the journal), same turn hold. It needs nobody after a restart.

The EXO launcher it replaced built an attended EXO coordinator. After every
restart that coordinator waits for its owner's
`POST /v1/exo/session/activate`. Until then every Slice model reads
`unknown / exo_group_ownership_unconfirmed`. Capacity refresh stops there, so
grants of the gateway's own queued reservations are never renewed and expire
into gpu-0's `hold` (ticket 1192, 2026-12-01).

### A 235B window (EXO coordinator)

The 235B runs only in a dedicated, attended window. Its owner runs it, and
admission on Slice depends on them for the length of the window.

1. Pick an EXO composition sealed at the current commit, for example
   `sealed-gateway-8c98067-079bcc27`. Its `queue.json` includes the 235B. Check
   it with `<runtime python> -I -B <dir>/gateway.py --inspect`.
2. Back up the run script and point its `exec` line at that composition's
   `gateway.py`. Then TERM the gateway. If the old process hangs in shutdown
   with no child processes and no running executions, SIGKILL it.
3. The coordinator owner sends `POST https://models-cs.samtg.xyz/v1/exo/session/activate`
   with their own Authorization header. Capacity then leaves
   `exo_group_ownership_unconfirmed`.
4. To end the window, restore the backed-up run script and TERM the gateway
   again. Do the same if the owner can't stay for the window.
