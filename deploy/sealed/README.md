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

- Obelisk's `stint_policy.idle_grace_seconds` is 300, the same as Slice's. A
  conversation keeps scheduling preference across the gaps a turn spends on
  tools and compaction (docs 429 and 768). At 30 seconds, a slow tool round
  lost the turn.
- Obelisk serves `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` with an 8192 MB
  reservation, so seats running on Obelisk read images there too. The gateway
  starts `mlx_vlm.server` from `~/code/mlx-vlm-server/.venv` when it is needed.
- On Obelisk, `ordinary-queue.json` is kept identical to `queue.json`. Slice's
  `ordinary-queue.json` differs from its `queue.json` and is not repo-owned yet,
  so it is carried over from the live composition.
