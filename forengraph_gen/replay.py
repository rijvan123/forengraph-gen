# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""replay.py - replays of the real D1 evidence-destroying incidents (Section 2.5, 'Replay (real incidents)').
Their logs were forwarded before the anti-forensic action, so what the action would have destroyed on a host
without forwarding is known. Step 1 (markers): scan each incident's hash-verified raw logs for the action -
clearing events (Security 1102, System 104 with the cleared channel), logging-configuration events (Security 4719,
Sysmon 4/16) and command lines (wevtutil cl, Clear-EventLog, auditpol, sysmon -u, fltmc unload, service stops,
Defender tampering, del/Remove-Item/sdelete, ...) chosen by the incident's v20.1 technique family. Only marker times,
kinds and channel names are written. Step 2 (operator): remove the events that the action destroys:
  clear(channel c, time t)   -> every event of c before t (all four channels if c is unknown)
  disable_log(c, t)          -> every event of c from t on (Sysmon for sysmon -u / fltmc; Security for auditpol)
  disable_tool(t)            -> Sysmon events from t on when the tool is Sysmon; otherwise nothing in E1 (logged)
  file_del(t)                -> creation artefacts (FILE_WRITE, FILE_TIME) of files deleted at or after t
Ground-truth grade per incident (as at S0): A >= 100 observed events precede the first marker; B >= 100 follow the
last marker (disable-type actions); C fewer events on both sides; D no marker found.
Usage: python3 -I scripts/run.py forengraph_gen.replay <d1_incidents.csv> <d1_file_list.csv> <logs_root> <out_json> <out_csv>"""
import collections, csv, json, re, sys
from forengraph_gen.e1_build import records_of, chan_of
from forengraph_gen.schema import CH

CMD = {
    "clear": re.compile(r"wevtutil(\.exe)?\W+(cl|clear-log)\b|clear-eventlog|remove-eventlog", re.I),
    "disable_log": re.compile(r"auditpol(\.exe)?.*(/set|/clear|/remove)|wevtutil(\.exe)?\W+(sl|set-log)\b.*(/e:false|/enabled:false)|"
                              r"sysmon(64)?(\.exe)?[\x22\x27]?\s+-u|fltmc(\.exe)?[\x22\x27]?\s+unload|logman(\.exe)?[\x22\x27]?\s+(stop|update)|"
                              r"(sc(\.exe)?|stop-service|set-service).*\b(eventlog|sysmon(64)?)\b", re.I),
    "disable_tool": re.compile(r"set-mppreference.*-disable|add-mppreference.*-exclusion|mpcmdrun(\.exe)?.*-removedefinitions|"
                               r"(sc(\.exe)?[\x22\x27]?\s+(stop|config|delete)|stop-service|set-service).*\b(windefend|sense|wdnissvc|wscsvc|mpssvc|sysmon(64)?)\b|"
                               r"taskkill.*(msmpeng|sysmon|defender|mssense|cyserver|edr|antivirus)|disableantispyware|disablerealtimemonitoring|"
                               r"sc(\.exe)?[\x22\x27]?\s+config\s+\S+\s+start=\s*disabled|reg(\.exe)?[\x22\x27]?\s+add\s+.*(windows defender|specialaccounts|policies\\microsoft\\windows\\system)", re.I),
    "file_del": re.compile(r"(^|[\s\\\"'])(del|erase)(\.exe)?\s|remove-item|\brm\s+-|sdelete|cipher(\.exe)?[\x22\x27]?\s+/w|\brmdir\b|\brd\s+/s", re.I),
    "indicator": re.compile(r"fsutil(\.exe)?[\x22\x27]?\s+(file\s+setzerodata|usn\s+deletejournal)|\bnet1?(\.exe)?[\x22\x27]?\s+(use|share)\s+.*/del|cmdkey(\.exe)?[\x22\x27]?\s+/delete|"
                            r"clear-history|consolehost_history", re.I),
}
CLEAR_CHAN = re.compile(r"(?:wevtutil(?:\.exe)?\W+(?:cl|clear-log)\s+[\"']?([\w\-/ ]+?)[\"']?(?:\s|$))|(?:clear-eventlog\s+(?:-logname\s+)?[\"']?(\w+))", re.I)

def families_for(ids):
    fam = set()
    for v in ids:
        if v == "T1685.005": fam |= {"clear"}
        elif v in ("T1685.001", "T1690"): fam |= {"disable_log"}
        elif v == "T1685" or v.startswith("T1685."): fam |= {"disable_tool", "disable_log"}
        elif v == "T1070.004": fam |= {"file_del"}
        elif v == "T1070" or v.startswith("T1070."): fam |= {"indicator", "file_del", "clear"}
    return fam

def chan_from_text(s):
    s = (s or "").lower()
    if "sysmon" in s: return "Sysmon"
    if "security" in s: return "Security"
    if "powershell" in s: return "PowerShell"
    if "system" in s: return "System"
    return None

def scan(fam, paths):
    markers, n_events, times = [], 0, []
    for p, fch in paths:
        recs, fmt = records_of(p)
        for eid, t, chan, host, xpid, rid, d in recs:
            if t is None: continue
            n_events += 1; times.append(t); ch = chan_of(chan, fch)
            if "clear" in fam and ((ch == "Security" and eid == 1102) or (ch == "System" and eid == 104)):
                markers.append({"t": t, "kind": "clear", "channel": "Security" if eid == 1102 else chan_from_text(d.get("Channel") or d.get("param1")), "src": f"{ch}:{eid}"})
                continue
            if "disable_log" in fam and ((ch == "Security" and eid == 4719) or (ch == "Sysmon" and eid in (4, 16))):
                markers.append({"t": t, "kind": "disable_log", "channel": "Security" if eid == 4719 else "Sysmon", "src": f"{ch}:{eid}"}); continue
            if "file_del" in fam and ch == "Sysmon" and eid in (23, 26):
                markers.append({"t": t, "kind": "file_del", "channel": None, "src": f"{ch}:{eid}"}); continue
            cmd = d.get("CommandLine") or d.get("ScriptBlockText") or d.get("Process Command Line") or ""
            if cmd:
                for k in sorted(fam):
                    if CMD[k].search(cmd):
                        c = None
                        if k == "clear":
                            m = CLEAR_CHAN.search(cmd); c = chan_from_text(m.group(1) or m.group(2)) if m else None
                        elif k in ("disable_log", "disable_tool"):
                            c = "Sysmon" if re.search(r"sysmon|fltmc", cmd, re.I) else ("Security" if re.search(r"auditpol", cmd, re.I) else ("ALL" if re.search(r"eventlog", cmd, re.I) else None))
                        markers.append({"t": t, "kind": k, "channel": c, "src": f"{ch}:{eid}:cmd"}); break
    return markers, n_events, sorted(times)

def main():
    inc_csv, flist, root, out_json, out_csv = sys.argv[1:6]
    inc = {r["incident_id"]: r for r in csv.DictReader(open(inc_csv)) if r["evidence_destroying"] == "True"}
    files = collections.defaultdict(list)
    for r in csv.DictReader(open(flist)):
        if r["incident_id"] in inc: files[r["incident_id"]].append((f"{root}/{r['file']}", r["channel"]))
    out, rows = {}, []
    for iid in sorted(inc):
        fam = families_for([v for v in inc[iid]["attack_v20_1_ids"].split(";") if v])
        mk, n, times = scan(fam, files[iid])
        mk.sort(key=lambda m: m["t"])
        before = sum(1 for t in times if mk and t < mk[0]["t"]); after = sum(1 for t in times if mk and t > mk[-1]["t"])
        grade = "D" if not mk else ("A" if before >= 100 else ("B" if after >= 100 and any(m["kind"] in ("disable_log", "disable_tool") for m in mk) else "C"))
        out[iid] = {"families": sorted(fam), "markers": mk[:200], "n_markers": len(mk), "events": n, "grade": grade}
        rows.append({"incident_id": iid, "v20_1_ids": inc[iid]["attack_v20_1_ids"], "families": ";".join(sorted(fam)), "events": n,
                     "n_markers": len(mk), "marker_kinds": ";".join(f"{k}:{v}" for k, v in collections.Counter(m["kind"] for m in mk).items()),
                     "events_before_first_marker": before, "events_after_last_marker": after, "grade": grade,
                     "channels": inc[iid]["channels"], "year": inc[iid]["descriptor_year"]})
    json.dump(out, open(out_json, "w"), indent=0)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(collections.Counter(r["grade"] for r in rows))

def replay_mask(ev, markers):
    """Apply the replay operator to the raw event list; returns a bool array of removed events."""
    import numpy as np
    t, ch, et = ev["t"], ev["chan"], ev["etype"]
    rem = np.zeros(len(t), bool)
    allc = list(CH.values())
    for m in markers:
        cs = [CH[m["channel"]]] if m["channel"] in CH else allc
        if m["kind"] == "clear": rem |= np.isin(ch, cs) & (t < m["t"])
        elif m["kind"] == "disable_log": rem |= np.isin(ch, cs) & (t >= m["t"])
        elif m["kind"] == "disable_tool" and m["channel"] == "Sysmon": rem |= (ch == CH["Sysmon"]) & (t >= m["t"])
        elif m["kind"] == "file_del":
            from forengraph_gen.schema import ET
            dels = set(ev["dst"][(et == ET["FILE_DELETE"]) & (t >= m["t"])].tolist())
            rem |= np.isin(et, [ET["FILE_WRITE"], ET["FILE_TIME"]]) & np.isin(ev["dst"], list(dels))
    return rem

if __name__ == "__main__":
    main()
