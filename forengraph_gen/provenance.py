# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""provenance.py - Data Provenance Log (CSV) and acquired-evidence ledger for every S4 input file.
Columns: dataset, path, source_url, version (commit or release), licence, bytes, sha256, lfs_pointer_oid,
pointer_check (ok / mismatch_excluded / not_lfs), access_date_utc, use. Every file is also appended to the
'acquired' ledger store. Usage: python3 -I scripts/run.py forengraph_gen.provenance <s4_root> <out_csv> <ledger_jsonl>"""
import csv, glob, json, os, sys, time
from forengraph_gen.ledger import Ledger, sha256_file, verify

SETS = [  # dataset, local root, glob, url prefix, version file or text, licence, use
    ("D1 Splunk attack_data (descriptors and pointer stubs)", "dl/d1_repo", "datasets/**/*.yml", "git+https://github.com/splunk/attack_data@", "dl/d1_head.txt", "Apache-2.0", "E1 labels and LFS pointers"),
    ("D2 MemMal-D2024", "dl/d2", "*.csv", "https://raw.githubusercontent.com/mpasco/MemMal-D2024/main/Benign%20and%20Malware%20Features-CSV%20Files/", "dl/d2_head.txt", "Apache-2.0", "E2 memory graphs"),
    ("D3 OTRF Security-Datasets", "dl/d3_repo", "datasets/atomic/**/*.*", "git+https://github.com/OTRF/Security-Datasets@", "dl/d3_head.txt", "MIT", "E1 cross-source test (never in training)"),
    ("D4 MOTIF (dataset/ only; MOTIF.7z never fetched)", "dl/d4_repo", "dataset/*", "git+https://github.com/boozallen/MOTIF@", "dl/d4_head.txt", "Booz Allen Public License v1.0", "E3 PE-structure graphs"),
    ("D5 PROVCON (Windows hosts; adopted at S4)", "dl/cand_provcon", "**/*.*", "git+https://github.com/NUS-Curiosity/provcon@", None, "CC BY 4.0 (stated on the NUS data portal; no licence file in the repository); analysed in place, not redistributed", "E1 external attack-path test"),
    ("MITRE ATT&CK Enterprise STIX", "dl/attack", "*.json", "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/", "v20.1", "ATT&CK Terms of Use", "technique crosswalk v20.1"),
]

def head(v, root):
    if v is None:
        import subprocess
        return subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if os.path.isfile(v): return open(v).read().split()[0]
    return v

def main():
    base, out_csv, led = sys.argv[1:4]
    os.chdir(base)
    rows = []
    # D1 Windows logs from the LFS media host (already pointer-checked by fetch_d1_all.sh)
    for r in csv.DictReader(open("logs/d1_provenance.csv")):
        rows.append({"dataset": "D1 Splunk attack_data (Windows logs, LFS)", "path": "dl/d1/" + r["path"], "source_url": r["source_url"],
                     "version": r["commit"], "licence": r["licence"], "bytes": r["bytes"], "sha256": r["sha256"],
                     "lfs_pointer_oid": r["pointer_oid"], "pointer_check": "ok" if r["status"] == "ok" else "mismatch_excluded",
                     "access_date_utc": r["accessed_utc"], "use": "E1 evidence graphs"})
    for ds, root, pat, url, ver, lic, use in SETS:
        v = head(ver, root)
        for p in sorted(glob.glob(os.path.join(root, pat), recursive=True)):
            if not os.path.isfile(p) or "/.git/" in p: continue
            rel = os.path.relpath(p, root)
            st = os.stat(p)
            rows.append({"dataset": ds, "path": os.path.relpath(p, "."), "source_url": url + (v + ":" + rel if url.startswith("git+") else rel.replace(" ", "%20")),
                         "version": v, "licence": lic, "bytes": st.st_size, "sha256": sha256_file(p), "lfs_pointer_oid": "",
                         "pointer_check": "not_lfs", "access_date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)), "use": use})
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if os.path.exists(led): os.remove(led)
    L = Ledger(led, "acquired", "keys/ledger_ed25519.pem")
    for r in rows:
        if r["pointer_check"] != "mismatch_excluded":
            L.append("acquired_file", r["path"], r["sha256"], {"dataset": r["dataset"], "version": r["version"]})
    pub = L.public_key_pem(); L.close()
    open(os.path.splitext(led)[0] + "_pubkey.pem", "w").write(pub)
    n, nb, err = verify(led, pub)
    summ = {}
    for r in rows:
        s = summ.setdefault(r["dataset"], {"files": 0, "bytes": 0, "excluded": 0})
        s["files"] += 1; s["bytes"] += int(r["bytes"]); s["excluded"] += r["pointer_check"] == "mismatch_excluded"
    json.dump({"datasets": summ, "ledger_entries": n, "ledger_batches": nb, "ledger_errors": err}, open(os.path.splitext(out_csv)[0] + "_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1), n, nb, err)

if __name__ == "__main__":
    main()
