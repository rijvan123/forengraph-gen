# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""update_doi.py - insert the Zenodo DOI everywhere the DOI token (10.5281/zenodo. followed by seven X) stands (R11).

Usage:
  python3 tools/update_doi.py <DOI> [--date YYYY-MM-DD] [--route A|B] [--docx file.docx ...] [--pdf] [--dry-run]

  <DOI>     10.5281/zenodo.<number>, or https://doi.org/10.5281/zenodo.<number>
  --date    release date written to CITATION.cff (date-released), .zenodo.json (publication_date), CITATION.bib (year,
            date) and CHANGELOG.md; default: today (UTC)
  --route   A (DOI reserved on a Zenodo draft): also writes "doi" into .zenodo.json; B (GitHub-Zenodo integration,
            concept DOI): leaves the field out, because Zenodo mints the DOI itself (default A)
  --docx    manuscript and cover-letter .docx files to update (Code availability, Data availability, software
            reference, cover letter); the token is replaced inside word/document.xml and every other XML part
  --pdf     rebuild a PDF next to each updated .docx with LibreOffice (soffice; the formula module is needed so that
            equations render)
  --dry-run print what would change and write nothing

Every file and field changed is printed and written to doi_update_report.json in the repository root."""
import datetime, json, os, re, shutil, subprocess, sys, tempfile, zipfile

TOKEN = "10.5281/zenodo." + "X" * 7   # built, so this file holds the token only in its header
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
TEXT_EXT = {".py", ".sh", ".toml", ".cfg", ".yaml", ".yml", ".md", ".txt", ".cff", ".bib", ".json", ".ipynb", ""}

def arg(name, default=None, many=False):
    a = sys.argv
    if name not in a: return [] if many else default
    i = a.index(name) + 1
    if many:
        out = []
        while i < len(a) and not a[i].startswith("--"): out.append(a[i]); i += 1
        return out
    return a[i]

def parse_doi(s):
    s = s.strip()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    if not re.fullmatch(r"10\.5281/zenodo\.\d+", s):
        sys.exit(f"update_doi: '{s}' is not a Zenodo DOI of the form 10.5281/zenodo.<number>")
    return s

def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("--"): sys.exit(__doc__)
    doi = parse_doi(sys.argv[1]); dry = "--dry-run" in sys.argv
    date = arg("--date", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"))
    datetime.date.fromisoformat(date)
    route = arg("--route", "A").upper(); docx = arg("--docx", many=True); pdf = "--pdf" in sys.argv
    changes = []

    # 1. token in every repository text file (README badge, CITATION.*, .zenodo.json, docs/, every header block)
    for d, ds, fs in os.walk(ROOT):
        ds[:] = [x for x in ds if x not in SKIP_DIRS]
        for f in fs:
            p = os.path.join(d, f); rel = os.path.relpath(p, ROOT)
            if os.path.splitext(f)[1].lower() not in TEXT_EXT or rel.startswith(("data/", "results/")): continue
            if rel == "tools/update_doi.py" or rel == "tools/check_metadata.py":
                pass  # their header blocks are updated like every other file; their TOKEN constants are kept
            try: s = open(p, encoding="utf-8").read()
            except UnicodeDecodeError: continue
            if TOKEN not in s: continue
            if rel in ("tools/update_doi.py", "tools/check_metadata.py"):
                lines = s.split("\n"); n = 0
                for i, line in enumerate(lines[:12]):
                    if line.startswith("# Archive :") and TOKEN in line: lines[i] = line.replace(TOKEN, doi); n += 1
                s2 = "\n".join(lines)
            else:
                n = s.count(TOKEN); s2 = s.replace(TOKEN, doi)
            if n:
                changes.append({"file": rel, "field": "DOI token", "count": n})
                if not dry: open(p, "w", encoding="utf-8").write(s2)

    # 2. release date and DOI fields
    cff = os.path.join(ROOT, "CITATION.cff"); s = open(cff).read()
    s = re.sub(r"^date-released:.*\n", "", s, flags=re.M)
    s = s.replace("\nversion: 1.0.0", f"\nversion: 1.0.0\ndate-released: \"{date}\"")
    changes.append({"file": "CITATION.cff", "field": "date-released", "value": date})
    if not dry: open(cff, "w").write(s)
    zj = os.path.join(ROOT, ".zenodo.json"); z = json.load(open(zj))
    z["publication_date"] = date; changes.append({"file": ".zenodo.json", "field": "publication_date", "value": date})
    if route == "A":
        z["doi"] = doi; changes.append({"file": ".zenodo.json", "field": "doi", "value": doi})
    else:
        z.pop("doi", None)
    if not dry: open(zj, "w").write(json.dumps(z, indent=2, ensure_ascii=False) + "\n")
    bib = os.path.join(ROOT, "CITATION.bib"); s = open(bib).read()
    s2 = re.sub(r"date = \{[^}]*\}", f"date = {{{date}}}", s)
    if s2 != s: changes.append({"file": "CITATION.bib", "field": "date", "value": date})
    if not dry: open(bib, "w").write(s2)
    ch = os.path.join(ROOT, "CHANGELOG.md"); s = open(ch).read()
    s2 = re.sub(r"## v1\.0\.0 \([^)]*\)", f"## v1.0.0 ({date})", s)
    if s2 != s: changes.append({"file": "CHANGELOG.md", "field": "release date", "value": date})
    if not dry: open(ch, "w").write(s2)

    # 3. manuscript and cover letter (.docx), then the PDF
    for f in docx:
        tmp = tempfile.mkdtemp(); n_tot = 0
        with zipfile.ZipFile(f) as zin, zipfile.ZipFile(os.path.join(tmp, "out.docx"), "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.endswith((".xml", ".rels")):
                    t = data.decode("utf-8"); n = t.count(TOKEN)
                    if n: n_tot += n; data = t.replace(TOKEN, doi).encode("utf-8")
                zout.writestr(item, data)
        if n_tot == 0:
            print(f"WARNING: no DOI token found in {f} (already updated, or the token is split across runs)")
        changes.append({"file": f, "field": "DOI token (Code availability, Data availability, software reference, cover letter)", "count": n_tot})
        if not dry and n_tot:
            shutil.copy2(os.path.join(tmp, "out.docx"), f)
            if pdf:
                r = subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", os.path.dirname(os.path.abspath(f)), f],
                                   capture_output=True, text=True, timeout=600)
                changes.append({"file": os.path.splitext(f)[0] + ".pdf", "field": "rebuilt PDF", "ok": r.returncode == 0})
        shutil.rmtree(tmp)

    # 4. refresh the SHA-256 manifest so it matches the updated files
    if not dry:
        import hashlib
        rows = []
        for d, ds, fs in os.walk(ROOT):
            ds[:] = sorted(x for x in ds if x not in SKIP_DIRS)
            for f in sorted(fs):
                p = os.path.join(d, f); rel = os.path.relpath(p, ROOT)
                if rel in ("MANIFEST.sha256", "doi_update_report.json"): continue
                rows.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {rel}")
        open(os.path.join(ROOT, "MANIFEST.sha256"), "w").write("\n".join(sorted(rows, key=lambda x: x.split("  ", 1)[1])) + "\n")
        changes.append({"file": "MANIFEST.sha256", "field": "SHA-256 of every file", "entries": len(rows)})

    for c in changes: print("  ", c)
    if not dry:
        json.dump({"doi": doi, "date": date, "route": route, "changes": changes},
                  open(os.path.join(ROOT, "doi_update_report.json"), "w"), indent=1)
    print(f"update_doi: {'would change' if dry else 'changed'} {len(changes)} file/field entries; DOI {doi}, date {date}")

if __name__ == "__main__":
    main()
