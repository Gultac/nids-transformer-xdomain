#!/usr/bin/env bash
# Push a kernel folder, wait for its committed run to finish, download the output.
#   usage: scripts/kaggle_run.sh <kernel dir> <output dir>      e.g. scripts/kaggle_run.sh kaggle/eda outputs/eda
#   env:   POLL=<seconds between status checks> (default 60), SKIP_PUSH=1 to only wait and download,
#          FILE_PATTERN=<regex> to download only matching output files
#          OUT_SUBDIR=<name>: the kernel's output folder under /kaggle/working whose contents go straight into
#          <output dir> (default: the basename of <output dir>)
set -uo pipefail
KDIR=${1:?kernel dir}
OUT=${2:?output dir}
POLL=${POLL:-60}
KAGGLE=${KAGGLE:-$HOME/.venvs/nids-transformer-xdomain/bin/kaggle}
ID=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$KDIR/kernel-metadata.json")

if [ -z "${SKIP_PUSH:-}" ]; then
  "$KAGGLE" kernels push -p "$KDIR" || exit 1
  sleep 20
fi

state=""
while true; do
  s=$("$KAGGLE" kernels status "$ID" 2>&1)
  echo "$(date '+%H:%M:%S') $s"
  case "$s" in
    *'status "'*COMPLETE*) state=complete; break ;;
    *'status "'*ERROR*|*'status "'*CANCEL*) state=failed; break ;;
  esac
  sleep "$POLL"
done

# Kaggle mirrors /kaggle/working, so files written to /kaggle/working/<name>/ arrive under <name>/; that folder
# is flattened into <output dir>.
TMPDL="$OUT.download"
rm -rf "$TMPDL" && mkdir -p "$TMPDL" "$OUT"
"$KAGGLE" kernels output "$ID" -p "$TMPDL" ${FILE_PATTERN:+--file-pattern "$FILE_PATTERN"} || exit 1
sub="$TMPDL/${OUT_SUBDIR:-$(basename "$OUT")}"
if [ -d "$sub" ]; then cp -R "$sub"/. "$OUT"/; rm -rf "$sub"; fi
cp -R "$TMPDL"/. "$OUT"/ && rm -rf "$TMPDL"
echo "run $state; output in $OUT:"; ls -la "$OUT"
[ "$state" = complete ]
