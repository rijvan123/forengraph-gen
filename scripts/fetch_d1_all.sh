#!/usr/bin/env bash
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# fetch_d1_all.sh - S4 acquisition of every D1 Windows core-channel log (Sysmon, Security, PowerShell, System)
# at the frozen commit from the LFS media host. A file is accepted only if its SHA-256 equals the LFS pointer oid;
# a mismatch is re-fetched once, then excluded and logged as an integrity failure. Nothing downloaded is executed.
# Usage: bash fetch_d1_all.sh <d1_files.csv> <dest_dir> <provenance_csv> <commit> [parallel]
set -u
FILES="$1"; DEST="$2"; PROV="$3"; COMMIT="$4"; PAR="${5:-6}"
export DEST COMMIT
fetch_one () {   # $1 rel path  $2 oid  $3 pointer size
  local rel="$1" oid="$2" size="$3" out="$DEST/$1" got="" status="mismatch" attempt
  local url="https://media.githubusercontent.com/media/splunk/attack_data/$COMMIT/$rel"
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && [ "$(sha256sum "$out" | cut -d' ' -f1)" = "$oid" ]; then status="ok"; got="$oid"; else
  for attempt in 1 2; do
    curl -sS -L --max-time 1200 -A "Mozilla/5.0 (compatible; research-fetch/1.0)" -o "$out" "$url" 2>/dev/null || true
    got=$(sha256sum "$out" 2>/dev/null | cut -d' ' -f1)
    if [ "$got" = "$oid" ]; then status="ok"; break; fi
  done; fi
  [ "$status" = "ok" ] || { mv -f "$out" "$out.rejected" 2>/dev/null; status="integrity_failure_excluded"; }
  echo "$rel,$url,$COMMIT,Apache-2.0,$oid,$size,$got,$(stat -c %s "$out" 2>/dev/null || echo 0),$status,$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
export -f fetch_one
echo "path,source_url,commit,licence,pointer_oid,pointer_size,sha256,bytes,status,accessed_utc" > "$PROV"
python3 -I -c "
import csv,sys
seen=set()
for r in csv.DictReader(open(sys.argv[1])):
    if r['channel'] in ('Sysmon','Security','PowerShell','System') and r['storage']=='lfs' and r['file'] not in seen:
        seen.add(r['file']); print(r['file'], r['lfs_oid'], r['bytes'])
" "$FILES" | xargs -P "$PAR" -n 3 bash -c 'fetch_one "$0" "$1" "$2"' >> "$PROV"
echo done
