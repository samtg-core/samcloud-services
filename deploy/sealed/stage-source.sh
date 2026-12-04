#!/bin/bash
# Stage a sealed, read-only source checkout of samcloud-services at one commit.
#
#   stage-source.sh <base checkout> <bundle file or ''> <full sha> <new dir>
#
# The hosts do not fetch from GitHub. A new commit arrives as a git bundle
# (`git bundle create x.bundle <base>..<branch>` on a machine with the repo),
# is fetched into a fresh clone of the host's existing sealed checkout, and the
# clone is left detached at <sha> with every tracked file read-only and singly
# linked — the shape gateway.py's `read_sealed` requires. Nothing is started.
set -euo pipefail
base=$1 bundle=$2 sha=$3 dest=$4
[[ $sha =~ ^[0-9a-f]{40}$ ]] || { echo "stage-source: need a full sha" >&2; exit 2; }
[[ -e $dest ]] && { echo "stage-source: $dest exists" >&2; exit 3; }
git clone -q --no-hardlinks --no-checkout "$base" "$dest"
if [[ -n $bundle ]]; then
  git -C "$dest" bundle verify -q "$bundle"
  git -C "$dest" fetch -q "$bundle" "+refs/heads/*:refs/remotes/bundle/*"
fi
git -C "$dest" -c advice.detachedHead=false checkout -q --detach "$sha"
[[ $(cat "$dest/.git/HEAD") == "$sha" ]] || { echo "stage-source: HEAD is not $sha" >&2; exit 4; }
chmod 700 "$dest"
git -C "$dest" ls-files -z | (cd "$dest" && xargs -0 chmod a-w)
echo "stage-source: $dest detached at $sha, tracked files read-only"
