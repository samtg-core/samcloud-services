#!/bin/bash
# Deploy one commit of samcloud-services to one host's sealed gateway.
#
#   deploy/sealed/deploy-host.sh <host> <commit>            # stage + verify only
#   deploy/sealed/deploy-host.sh <host> <commit> --restart  # ...then switch and restart
#
# Run from a working checkout that has <commit> (and the host's live commit).
# <host> names deploy/hosts/<host>/host.env. The host directory is read from
# <commit> itself, not from the working tree, so the configs staged are the
# ones that commit carries whatever is checked out. The JSON files listed in its
# CONFIGS replace the same-named pinned files of the live composition, so a
# config change is a reviewed commit to deploy/hosts/<host>/, never an edit on
# the host.
# LAUNCHER, when set, names a launcher template in the same directory that
# replaces the composition's gateway.py (reseal.py --launcher).
#
# Staging touches nothing live: a git bundle is shipped, a read-only source
# checkout is staged beside the live one (stage-source.sh), a new composition
# is sealed beside the live one (reseal.py) and checked with the launcher's own
# --inspect. --restart then backs up the run script, points its exec line at
# the new composition through restart-held.sh: the job is held on a placeholder,
# the old gateway and any native worker it left are stopped, then the run
# script is switched and launchd KeepAlive starts the new gateway. It then
# waits for /status to report the new loaded_commit.
# The rollback command is printed before anything is switched.
set -euo pipefail
host=${1:?host} commit=${2:?commit} mode=${3:-}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
commit=$(git -C "$repo" rev-parse --verify "$commit^{commit}")
short=${commit:0:7}
# The host's directory as <commit> has it: a checkout of another commit, or
# uncommitted edits, must not change what is staged (a 1997f6c stage from a
# 155d00e checkout came out with 155d00e's configs, task 1926).
cfgroot=$(mktemp -d -t "deploy-$host")
trap 'rm -rf "$cfgroot"' EXIT
git -C "$repo" archive "$commit" "deploy/hosts/$host" | tar -x -C "$cfgroot" || {
  echo "deploy: $short has no deploy/hosts/$host" >&2; exit 3; }
cfgdir="$cfgroot/deploy/hosts/$host"
# shellcheck disable=SC1091
. "$cfgdir/host.env"

remote() { ssh samcloud "$DEVICE -- bash -lc '$1'" < /dev/null 2>&1 | tr -d '\r' | grep -v -E '^Connecting|closed\.$' || true; }
ship() {  # ship <local file> <remote path>, in argument-sized base64 chunks (no stdin over the mesh)
  local src=$1 dst=$2 chunk
  remote "rm -f $dst.b64"
  base64 < "$src" | tr -d '\n' | fold -w 100000 | while read -r chunk || [[ -n $chunk ]]; do
    remote "printf %s $chunk >> $dst.b64"
  done
  remote "base64 -d < $dst.b64 > $dst && rm $dst.b64"
  local want got
  want=$(shasum -a 256 "$src" | cut -d' ' -f1)
  got=$(remote "shasum -a 256 $dst" | cut -d' ' -f1)
  [[ $want == "$got" ]] || { echo "deploy: shipping $src failed ($got != $want)" >&2; exit 5; }
}

exec_line=$(remote "grep -E \"^exec .*/gateway.py --serve\" $RUN_SCRIPT")
python=$(awk '{print $2}' <<<"$exec_line")
live_gw=$(grep -oE '/[^ ]+/gateway.py' <<<"$exec_line")
live_dir=${live_gw%/gateway.py}
ship "$here/reseal.py" "/tmp/reseal-$host.py"
live_policy=$(remote "/usr/bin/python3 /tmp/reseal-$host.py --policy $live_gw")
live_source=$(python3 -c 'import json,sys;print(json.loads(sys.argv[1])["source"])' "$live_policy")
live_commit=$(python3 -c 'import json,sys;print(json.loads(sys.argv[1])["commit"])' "$live_policy")
[[ -n $python && -n $live_dir && -n $live_source && $live_commit =~ ^[0-9a-f]{40}$ ]] || {
  echo "deploy: could not read the live composition from $RUN_SCRIPT" >&2; exit 4; }
echo "deploy: $host live ${live_commit:0:7} at $live_dir; target $short"

cfgsum=$( (cd "$cfgdir" && cat $CONFIGS ${LAUNCHER:-} /dev/null) | shasum -a 256 | cut -c1-8)
new_src="$XDIR/sealed-source-$short"
new_dir="$XDIR/sealed-gateway-$short-$cfgsum"
work="$XDIR/sealed-deploy-$short-$cfgsum"
remote "mkdir -p $work"

ship "$here/reseal.py" "$work/reseal.py"
ship "$here/stage-source.sh" "$work/stage-source.sh"
if [[ $(remote "test -d $new_src && cat $new_src/.git/HEAD") != "$commit" ]]; then
  bundle=$(mktemp -t gw-bundle).bundle
  git -C "$repo" branch -f "deploy/$host-$short" "$commit" >/dev/null
  git -C "$repo" bundle create -q "$bundle" "deploy/$host-$short" "^$live_commit"
  git -C "$repo" branch -D "deploy/$host-$short" >/dev/null
  ship "$bundle" "$work/src.bundle"
  remote "bash $work/stage-source.sh $live_source $work/src.bundle $commit $new_src"
fi
args=""
for name in $CONFIGS; do
  ship "$cfgdir/$name" "$work/$name"
  args="$args --config $name=$work/$name"
done
if [[ -n ${LAUNCHER:-} ]]; then
  ship "$cfgdir/$LAUNCHER" "$work/launcher-$LAUNCHER"
  args="$args --launcher $work/launcher-$LAUNCHER"
fi
if [[ $(remote "test -d $new_dir && echo yes") != yes ]]; then
  remote "/usr/bin/python3 $work/reseal.py --from $live_dir --to $new_dir --source $new_src --commit $commit $args"
fi
inspect=$(remote "cd /tmp && $python -I -B $new_dir/gateway.py --inspect 2>/dev/null")
grep -q "\"commit\": \"$commit\"" <<<"$inspect" || { echo "deploy: --inspect failed for $new_dir" >&2; echo "$inspect" | tail -3 >&2; exit 6; }
echo "deploy: $new_dir sealed and inspected ($(grep -oE '"source_files_verified": [0-9]+' <<<"$inspect"))"
# --inspect does not run the queue's own startup checks; a config it accepted
# crash-looped Obelisk on 4 Dec (ticket 1242). Run them before anything switches.
ship "$here/preflight-startup.py" "$work/preflight-startup.py"
preflight=$(remote "cd /tmp && $python -I -B $work/preflight-startup.py $new_src $new_dir 2>&1 | tail -1")
grep -q '^preflight-startup ok' <<<"$preflight" || { echo "deploy: startup preflight failed: $preflight" >&2; exit 7; }
echo "deploy: $preflight"
# Shipped while staging, so a staged composition can be switched by hand
# (an idle-gated switch) without a second run of this script.
ship "$here/restart-held.sh" "$work/restart-held.sh"

[[ $mode == --restart ]] || { echo "deploy: staged only; rerun with --restart to switch"; exit 0; }

stamp=$(date -u +%Y%m%dT%H%MZ)
backup="$RUN_SCRIPT.bak-$stamp-pre-$short"
echo "deploy: ROLLBACK: ssh samcloud \"$DEVICE -- bash -lc 'cp -p $backup $RUN_SCRIPT && pkill -TERM -f $new_dir/gateway.py'\" < /dev/null"
# Hold the job, stop the old gateway and any native worker it leaves behind,
# then switch (restart-held.sh; ticket 1251). The new gateway never starts
# beside an orphan of the old one.
remote "bash $work/restart-held.sh $RUN_SCRIPT $backup $live_dir $new_dir"
for _ in $(seq 1 60); do
  loaded=$(curl -s -m 5 -H @"$HOME/.samcloud/token.hdr" "$URL/status" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("loaded_commit",""))' 2>/dev/null || true)
  [[ $loaded == "$commit" ]] && { echo "deploy: $host serving $short"; exit 0; }
  sleep 5
done
echo "deploy: $host did not report $short within 5 minutes; use the ROLLBACK line above" >&2
exit 7
