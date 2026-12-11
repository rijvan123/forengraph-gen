#!/usr/bin/env bash
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# S4 re-run (9 Dec 2026): same probe list as S0 plus the latest-data candidates appended at the end.
# probe_hosts.sh - S0 host-reachability probes for the ForenGraph-GEN cloud workspace.
# One 10-second HTTPS request per host (no retries, no mirrors, no routing around a block).
# Output: CSV with host, purpose, URL, method, HTTP status, curl exit code, seconds, bytes, verdict, note.
# Usage: bash probe_hosts.sh > host_probe.csv
set -u
UA="Mozilla/5.0 (compatible; s0-readiness-probe/1.0)"   # generic client name, no contact details
echo "probe_time_utc,host,purpose,url,method,http_status,curl_exit,seconds,bytes,verdict,note"

probe () {  # $1 host  $2 purpose  $3 url  $4 method (GET|HEAD)
  local host="$1" purpose="$2" url="$3" method="${4:-GET}" out rc code t b err verdict note
  local errf; errf=$(mktemp)
  if [ "$method" = "HEAD" ]; then
    out=$(curl -sS -I -L --max-time 10 -A "$UA" -o /dev/null -w "%{http_code} %{time_total} %{size_download}" "$url" 2>"$errf"); rc=$?
  else
    out=$(curl -sS -L --max-time 10 -A "$UA" -o /dev/null -w "%{http_code} %{time_total} %{size_download}" "$url" 2>"$errf"); rc=$?
  fi
  read -r code t b <<<"$out"
  err=$(tr '\n,' '  ' <"$errf" | sed 's/  */ /g' | cut -c1-160); rm -f "$errf"
  if [ "$rc" -eq 0 ] && [ "${code:-000}" -ge 200 ] && [ "${code:-000}" -lt 400 ]; then verdict="reachable"
  elif [ "$rc" -eq 0 ] && [ "${code:-000}" -ge 400 ]; then verdict="answers_${code}"
  elif [ "$rc" -eq 28 ]; then verdict="timeout_10s"
  elif echo "$err" | grep -q "403"; then verdict="blocked_403_proxy"
  else verdict="error"; fi
  note="$err"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),$host,$purpose,$url,$method,${code:-000},$rc,${t:-0},${b:-0},$verdict,\"$note\""
}

# GitHub family (D1, D3, D4, D2 and the ATT&CK STIX bundle live on GitHub)
probe github.com                   "web pages"                       "https://github.com/" GET
probe github.com                   "repo page (D1)"                  "https://github.com/splunk/attack_data" GET
probe github.com                   "commit feed (D1 HEAD)"           "https://github.com/splunk/attack_data/commits/master.atom" GET
probe api.github.com               "REST API root (anonymous)"       "https://api.github.com/" GET
probe raw.githubusercontent.com    "single files (D2 README)"        "https://raw.githubusercontent.com/mpasco/MemMal-D2024/main/README.md" GET
probe raw.githubusercontent.com    "ATT&CK STIX index"               "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/index.json" GET
probe media.githubusercontent.com  "Git LFS media host (root)"       "https://media.githubusercontent.com/" HEAD
probe codeload.github.com          "repository archives (HEAD only)" "https://codeload.github.com/mpasco/MemMal-D2024/tar.gz/refs/heads/main" HEAD
probe objects.githubusercontent.com "release assets host"            "https://objects.githubusercontent.com/" HEAD
# Python packages
probe pypi.org                     "PyPI JSON API"                   "https://pypi.org/pypi/torch/json" GET
probe files.pythonhosted.org       "PyPI file host"                  "https://files.pythonhosted.org/" HEAD
probe download.pytorch.org         "PyTorch CPU wheels index"        "https://download.pytorch.org/whl/cpu/torch/" GET
probe data.pyg.org                 "PyG CPU wheels index"            "https://data.pyg.org/whl/" GET
# Data and archives
probe huggingface.co               "Hugging Face (O1 EMBER2024)"     "https://huggingface.co/api/datasets?search=EMBER2024&limit=5" GET
probe zenodo.org                   "Zenodo REST API"                 "https://zenodo.org/api/records?q=ember&size=1" GET
probe data.mendeley.com            "Mendeley Data"                   "https://data.mendeley.com/" GET
probe ieee-dataport.org            "IEEE DataPort"                   "https://ieee-dataport.org/" GET
# Reference verification (S8)
probe doi.org                      "DOI resolver (D2 paper)"         "https://doi.org/10.1016/j.cose.2024.103864" HEAD
probe api.crossref.org             "Crossref REST (D2 paper)"        "https://api.crossref.org/works/10.1016/j.cose.2024.103864" GET
probe api.openalex.org             "OpenAlex REST (D2 paper)"        "https://api.openalex.org/works/doi:10.1016/j.cose.2024.103864" GET
# ATT&CK and journal
probe attack.mitre.org             "ATT&CK website"                  "https://attack.mitre.org/" GET
probe www.nature.com               "Scientific Reports guidelines"   "https://www.nature.com/srep/author-instructions/submission-guidelines" GET
# S4 additions: latest-data candidates and dataset hosts
probe data.mendeley.com            "Windows-APT 2025 (Mendeley Data)" "https://data.mendeley.com/datasets/b8fmtzvpy8/4" GET
probe huggingface.co               "EMBER2024 dataset page"          "https://huggingface.co/datasets/joyce8/EMBER2024" GET
probe raw.githubusercontent.com    "D2 MemMal-D2024 README"          "https://raw.githubusercontent.com/mpasco/MemMal-D2024/main/README.md" GET
