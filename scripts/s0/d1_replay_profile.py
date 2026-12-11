#!/usr/bin/env python3
# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""d1_replay_profile.py - event-level profile of the D1 evidence-destroying incidents (S0 replay check).

Streams the hash-verified Windows XML event logs (one <Event> record per record, Splunk XmlWinEventLog
format) with regular expressions only - no XML entity expansion, nothing executed - and reports per
incident: number of events, channels, hosts, time span, process nodes, the anti-forensic markers present
and how many events precede the first marker. That decides whether a replay has ground truth: the
evidence that the anti-forensic action would have destroyed must be present in the forwarded logs.
Usage: python3 -I d1_replay_profile.py <logs_dir_with_csvs> <downloaded_logs_root> <out_csv> <out_json>
"""
import collections, csv, json, os, re, sys
from datetime import datetime, timezone

logs_dir, root, out_csv, out_json = sys.argv[1:5]
desc = {r["descriptor"]: r for r in csv.DictReader(open(os.path.join(logs_dir, "d1_descriptors.csv"), encoding="utf-8"))}
files = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(logs_dir, "d1_files.csv"), encoding="utf-8")):
    if r["channel"] in ("Sysmon", "Security", "PowerShell", "System"):
        files[r["descriptor"]].append(r)
targets = [d for d, r in desc.items() if r["evidence_destroying"] == "True" and int(r["n_windows_core_channels"]) > 0]

RX = {
    "eid": re.compile(r"<EventID[^>]*>(\d+)</EventID>"),
    "time": re.compile(r"<TimeCreated SystemTime=['\"]([^'\"]+)['\"]"),
    "chan": re.compile(r"<Channel>([^<]+)</Channel>"),
    "host": re.compile(r"<Computer>([^<]+)</Computer>"),
    "pguid": re.compile(r"<Data Name=['\"]ProcessGuid['\"]>([^<]+)</Data>"),
    "cmd": re.compile(r"<Data Name=['\"](?:CommandLine|ScriptBlockText)['\"]>([^<]*)</Data>", re.S),
}
# anti-forensic markers, specific to each technique family (stated, conservative)
M_CLEAR = {("Security", "1102"), ("System", "104")}
M_DISABLE_LOG = {("Security", "4719"), ("Sysmon", "4"), ("Sysmon", "16")}
M_FILE_DEL = {("Sysmon", "23"), ("Sysmon", "26")}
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
def families_for(v20_ids):
    fam = set()
    for v in v20_ids:
        if v == "T1685.005": fam |= {"clear"}
        elif v in ("T1685.001", "T1690"): fam |= {"disable_log"}
        elif v == "T1685" or v.startswith("T1685."): fam |= {"disable_tool", "disable_log"}
        elif v == "T1070.004": fam |= {"file_del"}
        elif v == "T1070" or v.startswith("T1070."): fam |= {"indicator", "file_del", "clear"}
    return fam

def is_marker(ch, eid, rec, fam):
    if "clear" in fam and (ch, eid) in M_CLEAR: return "clear:" + eid
    if "disable_log" in fam and (ch, eid) in M_DISABLE_LOG: return "disable_log:" + eid
    if "file_del" in fam and (ch, eid) in M_FILE_DEL: return "file_del:" + eid
    c = RX["cmd"].search(rec)
    if c:
        for k in fam:
            if CMD[k].search(c.group(1)):
                return f"{k}:cmd({ch} {eid})"
    return None

def chan_name(c):
    c = c or ""
    if "Sysmon" in c: return "Sysmon"
    if c == "Security": return "Security"
    if "PowerShell" in c: return "PowerShell"
    if c == "System": return "System"
    return c

def parse_time(s):
    s = s.rstrip("Z")
    if "." in s:
        a, b = s.split(".", 1); s = a + "." + b[:6]
    try:
        return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
    except ValueError:
        return None

def records(path):
    buf = ""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            buf += line
            while "</Event>" in buf:
                rec, buf = buf.split("</Event>", 1)
                yield rec

out = []
for d in sorted(targets):
    fam = families_for([v for v in desc[d]["attack_v20_1_ids"].split(";") if v])
    evs = []  # (time, channel, eid, is_marker, marker_label)
    hosts, pguids, chans = set(), set(), collections.Counter()
    eids = collections.Counter(); markers = collections.Counter()
    for f in files[d]:
        p = os.path.join(root, f["file"])
        if not os.path.isfile(p):
            continue
        for rec in records(p):
            m_e, m_t = RX["eid"].search(rec), RX["time"].search(rec)
            if not (m_e and m_t):
                continue
            ch = chan_name((RX["chan"].search(rec) or [None, ""])[1] if RX["chan"].search(rec) else f["channel"])
            eid = m_e.group(1); t = parse_time(m_t.group(1))
            h = RX["host"].search(rec); g = RX["pguid"].search(rec)
            if h: hosts.add(h.group(1))
            if g: pguids.add(g.group(1))
            chans[ch] += 1; eids[f"{ch}:{eid}"] += 1
            label = is_marker(ch, eid, rec, fam)
            if label:
                markers[label] += 1
            evs.append((t, ch, eid, bool(label)))
    times = [e[0] for e in evs if e[0]]
    mt = [e[0] for e in evs if e[3] and e[0]]
    first_marker = min(mt) if mt else None
    last_marker = max(mt) if mt else None
    before = sum(1 for e in evs if e[0] and first_marker and e[0] < first_marker)
    after = sum(1 for e in evs if e[0] and last_marker and e[0] > last_marker)
    ts = sorted(times)
    span = (ts[-1] - ts[0]).total_seconds() if ts else 0.0
    rspan = (ts[int(0.99 * (len(ts) - 1))] - ts[int(0.01 * (len(ts) - 1))]).total_seconds() if ts else 0.0
    n = len(evs)
    if first_marker is None:
        gt = "D no technique marker found in the logs"
    elif before >= 100:
        gt = "A >=100 observed events precede the action (clearing/deletion replay has ground truth)"
    elif after >= 100:
        gt = "B >=100 observed events follow the action (suppression replay has ground truth)"
    else:
        gt = "C <100 events on either side (too thin for graph-level ground truth)"
    r = desc[d]
    out.append({
        "descriptor": d, "labels": r["labels_as_published"], "attack_v20_1_ids": r["attack_v20_1_ids"],
        "descriptor_date": r["date"], "channels": ";".join(f"{k}:{v}" for k, v in chans.most_common()),
        "n_events": n, "hosts": len(hosts), "process_guids": len(pguids),
        "first_event_utc": min(times).isoformat() if times else "", "last_event_utc": max(times).isoformat() if times else "",
        "span_seconds": round(span, 1), "span_seconds_p01_p99": round(rspan, 1), "event_year": min(times).year if times else "",
        "top_event_ids": ";".join(f"{k}x{v}" for k, v in eids.most_common(8)),
        "markers": ";".join(f"{k}x{v}" for k, v in markers.most_common()),
        "first_marker_utc": first_marker.isoformat() if first_marker else "",
        "marker_families": ";".join(sorted(fam)), "n_marker_events": len(mt),
        "events_before_first_marker": before, "events_after_last_marker": after, "ground_truth_assessment": gt,
    })

with open(out_csv, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
summary = {
    "incidents_profiled": len(out),
    "events_total": sum(o["n_events"] for o in out),
    "ground_truth_assessment": dict(collections.Counter(o["ground_truth_assessment"] for o in out)),
    "incidents_with_ge_1000_events": sum(1 for o in out if o["n_events"] >= 1000),
    "incidents_with_lt_50_events": sum(1 for o in out if o["n_events"] < 50),
    "event_years": dict(sorted(collections.Counter(str(o["event_year"]) for o in out).items())),
    "event_year_vs_descriptor_year_mismatch": sum(1 for o in out if str(o["event_year"]) and str(o["event_year"]) != o["descriptor_date"][:4]),
    "marker_definition": "technique-specific: T1685.005 -> Security 1102, System 104, wevtutil cl, Clear-/Remove-EventLog; T1685.001/T1690 -> Security 4719, Sysmon 4/16, auditpol set/clear, wevtutil sl /e:false, sysmon -u, fltmc unload, logman stop, service changes to EventLog/Sysmon; T1685 -> those plus Defender/EDR disabling commands, sc config <service> start= disabled, reg add to Defender/SpecialAccounts/System-policy keys; T1070.004 -> Sysmon 23/26 and delete commands; other T1070 -> fsutil setzerodata/deletejournal, net use|share /delete, cmdkey /delete, history clearing, deletes and clears",
}
json.dump(summary, open(out_json, "w", encoding="utf-8"), indent=2)
print(json.dumps(summary, indent=2))
for o in out:
    print(f"{o['n_events']:7d} ev  p01-99 span {o['span_seconds_p01_p99']:>8.0f}s  markers={o['n_marker_events']:4d} before={o['events_before_first_marker']:6d} after={o['events_after_last_marker']:6d}  {o['ground_truth_assessment'][:1]}  {o['descriptor'].replace('datasets/attack_techniques/','')}")
