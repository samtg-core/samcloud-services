#!/bin/bash
# Switch a sealed gateway with no moment where the old gateway's native workers
# and the new gateway run together.
#
#   restart-held.sh <run script> <backup path> <live composition dir> <new composition dir>
#
# Runs ON the host, as the service user. deploy-host.sh --restart ships and runs it.
#
# Why (ticket 1251): on 4 Dec at 21:47 Obelisk's old gateway was stopped while a
# Splash worker it had started was still up. Splash workers run in their own
# session, so the worker outlived the gateway, reparented to pid 1, and launchd's
# KeepAlive had already started the new gateway. The new gateway couldn't
# confirm lane B was gone, its handoff went uncertain, and dispatch paused until
# the orphan was stopped by hand at 22:35.
#
# Steps:
#   1. back up the run script and replace it with a hold (exec sleep), so that
#      KeepAlive restarts a placeholder, not a gateway;
#   2. TERM the old gateway and wait for it to exit. There is no deadline; a
#      progress line every 30 s says what it is waiting on;
#   3. TERM every orphan the old gateway left: a process of this user, parent
#      pid 1, listening on a worker port the old composition pins (or on the
#      gateway's VLM/whisper/embed child ports), and whose command matches that
#      worker. Wait for each to exit, again with progress lines and no deadline;
#   4. write the run script from the backup with its exec line on the new
#      composition, then end the hold. KeepAlive starts the new gateway.
set -euo pipefail
run=${1:?run script} backup=${2:?backup} live=${3:?live composition} new=${4:?new composition}
me=$(id -u)
hold_cmd="/bin/sleep 86399"

[[ -f $live/gateway.py && -f $new/gateway.py ]] || { echo "restart: composition missing" >&2; exit 2; }
grep -qE "^exec .*$live/gateway.py --serve" "$run" || { echo "restart: $run does not run $live" >&2; exit 2; }

wait_gone() {  # wait_gone <description> <pid>...; no deadline, a line every 30 s
  local what=$1; shift
  local n=0 alive
  while :; do
    alive=()
    for pid in "$@"; do
      # An exited process its parent has not reaped yet (a zombie) is gone.
      kill -0 "$pid" 2>/dev/null && [[ $(ps -o stat= -p "$pid" 2>/dev/null) != Z* ]] && alive+=("$pid")
    done
    ((${#alive[@]})) || return 0
    if ((n % 30 == 0)); then echo "restart: waiting ${n}s for $what to exit: ${alive[*]}"; fi
    sleep 1; n=$((n + 1))
  done
}

# 1. Hold.
cp -p "$run" "$backup"
mode=$(stat -f %Lp "$run")
printf '#!/bin/bash\n# deploy hold: gateway stopped on purpose; restore from %s\nexec %s\n' "$backup" "$hold_cmd" > "$run.hold"
chmod "$mode" "$run.hold"
mv "$run.hold" "$run"
echo "restart: run script held ($backup)"

# Worker ports and the command each one runs, from the OLD composition.
workers=$(/usr/bin/python3 - "$live" <<'PY'
import json, pathlib, sys
for path in sorted(pathlib.Path(sys.argv[1]).glob('*.json')):
    try:
        data = json.loads(path.read_text())
    except Exception:
        continue
    if isinstance(data, dict) and data.get('command') and type(data.get('port')) is int:
        # The last path-like argument (each worker's own cache dir): the
        # executable can show differently in ps (a framework Python does).
        paths = [arg for arg in data['command'][1:] if '/' in arg and '\n' not in arg]
        print(f"{data['port']}\t{(paths or data['command'])[-1]}")
PY
)
workers+=$'\n'"8801"$'\t'"mlx_vlm"$'\n'"8805"$'\t'"whisper_server.py"$'\n'"8806"$'\t'"embed_server.py"

# 2. The old gateway.
gateway_pattern="^[^ ]*[Pp]ython[^ ]* -I -B $live/gateway.py --serve"
old=$(pgrep -U "$me" -f "$gateway_pattern" || true)
if [[ -n $old ]]; then
  # shellcheck disable=SC2086
  kill -TERM $old
  echo "restart: TERM old gateway $old. If it hangs in uvicorn's background-task wait with nothing running, SIGINT ends it."
  # shellcheck disable=SC2086
  wait_gone "the old gateway" $old
fi
echo "restart: old gateway gone"

# 3. Orphaned workers.
orphans=()
while IFS=$'\t' read -r port pattern; do
  [[ -n $port ]] || continue
  for pid in $(lsof -nP -a -u "$me" -iTCP:"$port" -sTCP:LISTEN -t 2>/dev/null || true); do
    [[ $(ps -o ppid= -p "$pid" | tr -d ' ') == 1 ]] || continue
    ps -ww -o command= -p "$pid" | grep -qF -- "$pattern" || continue
    echo "restart: orphaned worker on :$port, pid $pid: $(ps -ww -o command= -p "$pid" | cut -c1-160)"
    orphans+=("$pid")
  done
done <<<"$workers"
if ((${#orphans[@]})); then
  kill -TERM "${orphans[@]}"
  wait_gone "orphaned workers" "${orphans[@]}"
fi
echo "restart: ${#orphans[@]} orphaned worker(s) stopped"

# 4. Switch and end the hold.
sed "s#$live/gateway.py --serve#$new/gateway.py --serve#" "$backup" > "$run.new"
grep -qE "^exec .*$new/gateway.py --serve" "$run.new" || { echo "restart: switch failed; hold left in place, restore $backup" >&2; exit 3; }
chmod "$mode" "$run.new"
mv "$run.new" "$run"
hold=$(pgrep -U "$me" -xf "$hold_cmd" || true)
# shellcheck disable=SC2086
[[ -z $hold ]] || kill -TERM $hold
echo "restart: run script on $new; hold ${hold:-not running} ended"
