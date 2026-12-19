#!/usr/bin/env bash
# Parallel chunked downloader for HF-hosted files (resumable per chunk).
# Usage: pget.sh <url> <out> <size_bytes> [npar]
set -u
URL="$1"; OUT="$2"; SIZE="$3"; NPAR="${4:-8}"
HFTOK=$(grep -o 'hf_[A-Za-z0-9]\{20,\}' "/home/z/my-project/upload/MORPH Weight Compression Project.md" | head -1)
CH=$((256*1024*1024))                       # 256 MiB chunks
NCH=$(( (SIZE + CH - 1) / CH ))
mkdir -p "$OUT.chunks"
pget_one() {                                # pget_one <idx>
  local i="$1"; local a=$(( i * CH )); local b=$(( a + CH - 1 ))
  [ $b -ge $SIZE ] && b=$(( SIZE - 1 ))
  local f="$OUT.chunks/$i"
  local want=$(( b - a + 1 ))
  if [ -f "$f" ] && [ "$(stat -c%s "$f")" = "$want" ]; then return 0; fi
  for att in 1 2 3 4 5 6 7 8; do
    timeout 900 curl -sL -r "$a-$b" -H "Authorization: Bearer $HFTOK" \
      -o "$f.part" "$URL" || { sleep 5; continue; }
    [ "$(stat -c%s "$f.part" 2>/dev/null)" = "$want" ] && mv "$f.part" "$f" && return 0
    sleep 5
  done
  echo "CHUNK $i FAILED" >> "$OUT.chunks/err.log"
  return 1
}
export -f pget_one 2>/dev/null || true
export URL OUT CH SIZE HFTOK
# bounded parallelism
i=0
while [ $i -lt $NCH ]; do
  running=0
  for j in $(seq $i $(( i + NPAR - 1 ))); do
    [ $j -lt $NCH ] || break
    pget_one "$j" &
  done
  wait
  i=$(( i + NPAR ))
  echo "[$(date +%H:%M:%S)] chunks $i/$NCH done" >> "$OUT.chunks/progress.log"
done
# assemble (only when every chunk is present)
for j in $(seq 0 $(( NCH - 1 ))); do
  [ -f "$OUT.chunks/$j" ] || { echo "MISSING CHUNK $j - aborting assemble" >> "$OUT.chunks/err.log"; exit 1; }
done
cat $(for j in $(seq 0 $(( NCH - 1 ))); do printf "%s " "$OUT.chunks/$j"; done) > "$OUT"
rm -rf "$OUT.chunks"
echo "ASSEMBLED $OUT $(stat -c%s "$OUT")"
