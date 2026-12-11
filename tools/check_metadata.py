# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""check_metadata.py - release check for author metadata and placeholders (R11).

Fails (exit code 1) if
  * any text file still holds a placeholder: [Author...], [Your Name], [Affiliation...], [City...], 'Your Name', TODO,
    example.com or user@ (author fields must be filled in);
  * the Zenodo DOI token (10.5281/zenodo. followed by seven X) remains after update_doi.py has run (CITATION.cff then holds a real DOI);
    before that, the token is allowed and only counted;
  * a code or configuration file lacks the six-line author header block;
  * README.md, CITATION.cff, CITATION.bib, .zenodo.json, LICENSE, pyproject.toml or docs/ miss a required author field;
  * any file mentions a writing-tool self-reference (terms are stored encoded so this file does not trip itself).
Usage: python3 tools/check_metadata.py [repo_dir] [--report report.json]"""
import base64, json, os, re, sys

ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else \
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = sys.argv[sys.argv.index("--report") + 1] if "--report" in sys.argv else None

TITLE = "ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction"
NAME, EMAIL, GH = "Rijvan Beg", "rijvan.beg@gmail.com", "rijvan123"
AFF = "Department of Computer Science and Engineering, SRM University-AP"
CITY = "Amaravati-522240, Andhra Pradesh, India"
TOKEN = "10.5281/zenodo." + "X" * 7   # built, so this file holds the token only in its header
HEADER_KEYS = ["# Project : " + TITLE, "# Author  : Rijvan Beg <rijvan.beg@gmail.com>", "# Affil.  : " + AFF,
               "# Code    : https://github.com/rijvan123/forengraph-gen", "# Archive : https://doi.org/10.5281/zenodo.",
               "# Licence : MIT"]
PLACEHOLDERS = [r"\[\s*Author[^\]]*\]", r"\[\s*Your Name[^\]]*\]", r"\[\s*Affiliation[^\]]*\]", r"\[\s*City[^\]]*\]",
                r"Your Name", r"\bTODO\b", r"example\.com", r"(?<![\w.])user@"]
# encoded so that this checker contains none of the words it looks for
SELF_REF = [base64.b64decode(x).decode() for x in
            ("Q2xhdWRl", "QW50aHJvcGlj", "QUkgYXNzaXN0YW50", "YXMgYW4gQUk=", "bGFuZ3VhZ2UtbW9kZWwgdG9vbA==", "Q2hhdEdQVA==")]
CODE_EXT = {".py", ".sh", ".toml", ".cfg", ".yaml", ".yml", ".ipynb"}
CODE_NAMES = {"requirements.txt", "requirements-magic.txt", ".gitignore"}
TEXT_EXT = CODE_EXT | {".md", ".txt", ".cff", ".bib", ".json", ".csv", ".pem", ".jsonl", ""}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
# data files are produced by the pipeline from public datasets and are only scanned for the DOI token and self-references
DATA_DIRS = ("data/", "results/")

def files():
    for d, ds, fs in os.walk(ROOT):
        ds[:] = [x for x in ds if x not in SKIP_DIRS]
        for f in fs:
            yield os.path.relpath(os.path.join(d, f), ROOT)

def main():
    fails, tokens, checked, headers = [], [], 0, 0
    cff = open(os.path.join(ROOT, "CITATION.cff")).read()
    doi_final = TOKEN not in cff and re.search(r"^doi:\s*10\.5281/zenodo\.\d+", cff, re.M) is not None
    for rel in sorted(files()):
        ext = os.path.splitext(rel)[1].lower(); base = os.path.basename(rel)
        if ext not in TEXT_EXT and base not in CODE_NAMES: continue
        p = os.path.join(ROOT, rel)
        if os.path.getsize(p) > 20_000_000: continue
        try: s = open(p, encoding="utf-8").read()
        except UnicodeDecodeError: continue
        checked += 1
        is_data = rel.startswith(DATA_DIRS)
        if rel != "tools/check_metadata.py" and not is_data:
            for pat in PLACEHOLDERS:
                for m in re.finditer(pat, s):
                    fails.append({"file": rel, "problem": "placeholder", "text": m.group(0),
                                  "line": s.count("\n", 0, m.start()) + 1})
        for w in SELF_REF:
            for m in re.finditer(r"\b" + re.escape(w) + r"\b", s, re.I):
                fails.append({"file": rel, "problem": "writing-tool self-reference", "text": m.group(0),
                              "line": s.count("\n", 0, m.start()) + 1})
        n_tok = s.count(TOKEN)
        if n_tok:
            tokens.append({"file": rel, "count": n_tok})
            if doi_final: fails.append({"file": rel, "problem": "DOI token left after update_doi.py", "count": n_tok})
        if (ext in CODE_EXT or base in CODE_NAMES) and ext != ".ipynb":
            head = "\n".join(s.splitlines()[:12])
            missing = [k for k in HEADER_KEYS if k not in head]
            if missing: fails.append({"file": rel, "problem": "header block incomplete", "missing": missing})
            else: headers += 1
    # required author fields per metadata file
    need = {"README.md": [TITLE, NAME, EMAIL, AFF, CITY, GH, "zenodo"],
            "CITATION.cff": [TITLE, "family-names: Beg", "given-names: Rijvan", EMAIL, AFF, CITY, "license: MIT", "version: 1.0.0"],
            "CITATION.bib": [TITLE, "Beg, Rijvan", "10.5281/zenodo."],
            ".zenodo.json": [TITLE, "Beg, Rijvan", AFF, EMAIL, '"MIT"'],
            "LICENSE": ["MIT License", "Copyright (c) 2026 Rijvan Beg"],
            "pyproject.toml": [NAME, EMAIL, 'version = "1.0.0"', 'license = "MIT"'],
            "docs/index.md": [TITLE, NAME, EMAIL, AFF]}
    for rel, keys in need.items():
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p): fails.append({"file": rel, "problem": "missing file"}); continue
        s = open(p, encoding="utf-8").read()
        for k in keys:
            if k not in s: fails.append({"file": rel, "problem": "missing field", "field": k})
    json.loads(open(os.path.join(ROOT, ".zenodo.json")).read())
    out = {"repo": ROOT, "text_files_checked": checked, "code_files_with_header": headers, "doi_final": doi_final,
           "doi_token_files": tokens, "failures": fails, "status": "PASS" if not fails else "FAIL"}
    if REPORT: json.dump(out, open(REPORT, "w"), indent=1)
    print(f"check_metadata: {out['status']} - {checked} text files, {headers} code/config headers, "
          f"DOI {'final' if doi_final else 'token pending'} ({sum(t['count'] for t in tokens)} token(s) in {len(tokens)} files), "
          f"{len(fails)} failure(s)")
    for f in fails[:50]: print("  FAIL", f)
    return 0 if not fails else 1

if __name__ == "__main__":
    sys.exit(main())
