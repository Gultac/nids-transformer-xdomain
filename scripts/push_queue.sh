#!/usr/bin/env bash
# Push several built kernels; when Kaggle refuses a push (e.g. too many concurrent sessions), retry every RETRY
# seconds until it is accepted. Then wait for each kernel and download its output (scripts/kaggle_run.sh).
#   usage: scripts/push_queue.sh "<build dir>|<output dir>|<out subdir>|<file pattern>" ...
set -uo pipefail
KAGGLE=${KAGGLE:-$HOME/.venvs/nids-transformer-xdomain/bin/kaggle}
RETRY=${RETRY:-300}
for spec in "$@"; do
  IFS='|' read -r kdir out sub pat <<< "$spec"
  until msg=$("$KAGGLE" kernels push -p "$kdir" 2>&1) && [[ "$msg" == *"successfully pushed"* ]]; do
    echo "$(date '+%H:%M:%S') push refused for $kdir: $(echo "$msg" | tail -1); retrying in ${RETRY}s"
    sleep "$RETRY"
  done
  echo "$(date '+%H:%M:%S') $msg"
  sleep 20
done
status=0
for spec in "$@"; do
  IFS='|' read -r kdir out sub pat <<< "$spec"
  SKIP_PUSH=1 OUT_SUBDIR="$sub" FILE_PATTERN="$pat" KAGGLE="$KAGGLE" scripts/kaggle_run.sh "$kdir" "$out" || status=1
done
exit $status
