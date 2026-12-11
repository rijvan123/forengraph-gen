#!/usr/bin/env bash
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# fetch_d1_lfs.sh - fetch D1 (Splunk attack_data) Git LFS logs from the LFS media host and accept a
# file only if its SHA-256 equals the oid in its pointer stub. Mismatch -> logged, re-fetched once, then excluded.
# Usage: bash fetch_d1_lfs.sh <repo_dir> <list_of_repo_relative_paths.txt> <dest_dir> <provenance_csv>
# Never executes anything it downloads.
set -u
REPO="$1"; LIST="$2"; DEST="$3"; PROV="$4"
UA="Mozilla/5.0 (compatible; s0-readiness-probe/1.0)"
BASE="https://media.githubusercontent.com/media/splunk/attack_data/master"
COMMIT=$(git -C "$REPO" rev-parse HEAD)
[ -f "$PROV" ] || echo "path,source_url,commit,licence,pointer_oid,pointer_size,sha256,bytes,status,accessed_utc" > "$PROV"
while IFS= read -r rel; do
  [ -z "$rel" ] && continue
  ptr="$REPO/$rel"
  oid=$(sed -n 's/^oid sha256:\([0-9a-f]\{64\}\)$/\1/p' "$ptr"); psize=$(sed -n 's/^size \([0-9]*\)$/\1/p' "$ptr")
  out="$DEST/$rel"; mkdir -p "$(dirname "$out")"
  status="mismatch"
  for attempt in 1 2; do
    curl -sS -L --max-time 300 -A "$UA" -o "$out" "$BASE/$rel" || true
    got=$(sha256sum "$out" 2>/dev/null | cut -d' ' -f1)
    if [ "$got" = "$oid" ]; then status="ok"; break; fi
  done
  [ "$status" = "ok" ] || { mv -f "$out" "$out.rejected" 2>/dev/null; }
  echo "$rel,$BASE/$rel,$COMMIT,Apache-2.0,$oid,$psize,$got,$(stat -c %s "$out" 2>/dev/null || echo 0),$status,$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$PROV"
done < "$LIST"
