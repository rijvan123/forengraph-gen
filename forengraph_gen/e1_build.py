# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""e1_build.py - Algorithm 1 (E1 part): streaming parse of Windows event logs into pseudonymised temporal
heterogeneous evidence graphs (schema v1).

* Reads XML event logs record by record with regular expressions (no XML entity expansion) and classic
  key=value WinEventLog text exports (66 D1 files); nothing in the data is executed.
* Every identity (process GUID or host|PID, path, registry key, IP:port or DNS name, user, host) is replaced by a
  keyed HMAC-SHA-256 pseudonym before it is written (layer L3). Raw identifiers never leave this module.
* Node attributes are coarse classes (extension, directory class, hive, port class, internal/external, well-known
  account class) plus the executable basename of process images (vocabulary fitted later on training data only).
* Output per incident: <out>/<incident_id>.npz with nodes (type, attr codes, token) and edges (time, type, src,
  dst, channel, Event ID, EventRecordID), all in time order; plus a per-incident summary row.
Usage: python3 -I -m forengraph_gen.e1_build <file_list.csv> <logs_root> <hmac_key_file> <out_dir> <summary_csv> [procs]
  file_list.csv columns: incident_id, descriptor, file, channel
"""
import csv, collections, hashlib, hmac, ipaddress, os, re, sys
from datetime import datetime, timezone
from multiprocessing import Pool
import numpy as np
from forengraph_gen.schema import NT, ET, CH

RX_EID = re.compile(r"<EventID[^>]*>(\d+)</EventID>")
RX_TIME = re.compile(r"<TimeCreated SystemTime=['\"]([^'\"]+)['\"]")
RX_CHAN = re.compile(r"<Channel>([^<]+)</Channel>")
RX_HOST = re.compile(r"<Computer>([^<]+)</Computer>")
RX_EXEC = re.compile(r"<Execution ProcessID=['\"](\d+)['\"]")
RX_RID = re.compile(r"<EventRecordID>(\d+)</EventRecordID>")
RX_DATA = re.compile(r"<Data Name=['\"]([^'\"]+)['\"]>([^<]*)</Data>")
RX_TXT_START = re.compile(r"^(\d\d)/(\d\d)/(\d{4}) (\d\d):(\d\d):(\d\d) ([AP]M)\s*$")
RX_KV = re.compile(r"^\s*([A-Za-z][A-Za-z ]{1,40}?):\s*(.*?)\s*$")

KEY = None  # HMAC key, set per worker

def pseudo(kind, value):
    """Keyed pseudonym (HMAC-SHA-256, 16 hex chars) of one identity; equation (4)."""
    return hmac.new(KEY, f"{kind}|{value}".encode("utf-8", "replace"), hashlib.sha256).hexdigest()[:16]

def g(d, *names):
    for n in names:
        v = d.get(n)
        if v not in (None, "", "-"):
            return v
    return None

def norm_path(p):
    return p.strip().lower().replace("/", "\\") if p else None

# ---- coarse attribute classes (no identity) -------------------------------------------------------------------
DIRS = [("\\windows\\system32", 1), ("\\windows\\syswow64", 1), ("\\windows\\", 2), ("\\program files", 3),
        ("\\programdata", 4), ("\\appdata\\local\\temp", 5), ("\\temp\\", 5), ("\\users\\", 6), ("\\\\", 7), ("\\device\\", 8)]
EXT = ["exe", "dll", "sys", "ps1", "bat", "cmd", "vbs", "js", "hta", "lnk", "evtx", "log", "txt", "tmp", "dat", "zip",
       "doc", "docx", "xls", "xlsx", "pdf", "ini", "xml", "json", "msi", "scr", "cpl", "pipe"]
EXT_ID = {e: i + 1 for i, e in enumerate(EXT)}
HIVES = ["hklm", "hkcu", "hku", "hkcr", "hkcc", "\\registry\\machine", "\\registry\\user"]
WK_USERS = {"system": 1, "nt authority\\system": 1, "local service": 2, "nt authority\\local service": 2,
            "network service": 3, "nt authority\\network service": 3, "administrator": 4}

def file_attr(p):
    p = p or ""
    dclass = next((c for s, c in DIRS if s in p), 0)
    base = p.rsplit("\\", 1)[-1]
    ext = base.rsplit(".", 1)[-1] if "." in base else ""
    return dclass, EXT_ID.get(ext, 0 if not ext else len(EXT) + 1)

def reg_attr(p):
    p = p or ""
    return next((i + 1 for i, h in enumerate(HIVES) if p.startswith(h)), 0), 0

def net_attr(v):
    if not v: return 0, 0
    if ":" in v and v.rsplit(":", 1)[-1].isdigit():
        ip, port = v.rsplit(":", 1); port = int(port)
        pc = 1 if port < 1024 else (2 if port < 49152 else 3)
        try:
            a = ipaddress.ip_address(ip.strip("[]")); internal = 1 if (a.is_private or a.is_loopback or a.is_link_local) else 2
        except ValueError:
            internal = 0
        return pc, internal
    return 4, 0  # DNS name

def user_attr(u):
    u = (u or "").lower()
    if u.endswith("$"): return 5, 0
    return WK_USERS.get(u, WK_USERS.get(u.rsplit("\\", 1)[-1], 6)), 0

# ---- schema v1 rules: (edge_type, (src_type, src_key), (dst_type, dst_key)) ---------------------------------------
def sysmon_rules(eid, d, host):
    P = lambda k: ("P", k) if k else None
    F = lambda k: ("F", norm_path(k)) if k else None
    H = ("H", host)
    pg = g(d, "ProcessGuid")
    if eid == 1:
        return [("PROC_CREATE", P(g(d, "ParentProcessGuid")), P(pg)), ("EXEC", P(pg), F(g(d, "Image"))),
                ("RUNS_AS", P(pg), ("U", g(d, "User").lower()) if g(d, "User") else None)]
    if eid == 2: return [("FILE_TIME", P(pg), F(g(d, "TargetFilename")))]
    if eid == 3:
        ip, port = g(d, "DestinationIp"), g(d, "DestinationPort")
        return [("NET_CONNECT", P(pg), ("N", f"{ip}:{port}") if ip else None)]
    if eid in (4, 16): return [("LOG_CONTROL", H, ("C", "Sysmon"))]
    if eid == 5: return [("PROC_END", P(pg), H)]
    if eid == 6: return [("IMAGE_LOAD", H, F(g(d, "ImageLoaded")))]
    if eid == 7: return [("IMAGE_LOAD", P(pg), F(g(d, "ImageLoaded")))]
    if eid in (8, 10):
        return [("PROC_ACCESS", P(g(d, "SourceProcessGuid", "SourceProcessGUID")), P(g(d, "TargetProcessGuid", "TargetProcessGUID")))]
    if eid == 25: return [("PROC_ACCESS", P(pg), P(pg))]
    if eid in (11, 15, 29): return [("FILE_WRITE", P(pg), F(g(d, "TargetFilename")))]
    if eid in (12, 13, 14): return [("REG_WRITE", P(pg), ("R", norm_path(g(d, "TargetObject"))) if g(d, "TargetObject") else None)]
    if eid in (17, 18): return [("PIPE", P(pg), F(g(d, "PipeName")))]
    if eid == 22: return [("NET_RESOLVE", P(pg), ("N", norm_path(g(d, "QueryName"))) if g(d, "QueryName") else None)]
    if eid in (23, 26, 28): return [("FILE_DELETE", P(pg), F(g(d, "TargetFilename")))]
    # S4 additions to the Event ID table (edge types unchanged): raw disk read and WMI subscriptions
    if eid == 9: return [("OBJ_ACCESS", P(pg), F(g(d, "Device")))]
    if eid in (19, 20, 21):
        v = g(d, "Name", "Destination", "Consumer")
        return [("SERVICE_TASK", H, ("F", "wmi:" + v.lower()) if v else None)]
    return []

def security_rules(eid, d, host):
    def hp(pid):
        if not pid: return None
        try: v = int(pid, 16) if pid.lower().startswith("0x") else int(pid)
        except ValueError: v = pid
        return ("P", f"{host}|{v}")
    F = lambda k: ("F", norm_path(k)) if k else None
    H = ("H", host)
    U = lambda u: ("U", u.lower()) if u else None
    if eid == 4688:
        child = hp(g(d, "NewProcessId"))
        return [("PROC_CREATE", hp(g(d, "ProcessId")), child), ("EXEC", child, F(g(d, "NewProcessName"))),
                ("RUNS_AS", child, U(g(d, "TargetUserName", "SubjectUserName")))]
    if eid == 4689: return [("PROC_END", hp(g(d, "ProcessId")), H)]
    if eid in (4624, 4625, 4634, 4647, 4648, 4672, 4768, 4769, 4770, 4771, 4776, 4964):
        return [("LOGON", U(g(d, "TargetUserName", "SubjectUserName")), H)]
    if eid in (1102, 4719, 1100, 4715, 4817, 4906, 4907, 4912, 5447):
        return [("LOG_CONTROL", U(g(d, "SubjectUserName")) or H, ("C", "Security"))]
    if eid in (4656, 4658, 4660, 4663, 4670, 4657, 4659, 4662):
        ot = (g(d, "ObjectType") or "").lower()
        node = ("R", norm_path(g(d, "ObjectName"))) if "key" in ot else F(g(d, "ObjectName"))
        et = "REG_WRITE" if "key" in ot else ("FILE_DELETE" if eid in (4660, 4659) else "OBJ_ACCESS")
        return [(et, hp(g(d, "ProcessId")) or (U(g(d, "SubjectUserName")) and ("P", f"{host}|u:{g(d, 'SubjectUserName').lower()}")), node)]
    if eid in (5156, 5157, 5158, 5154, 5155, 5031, 5152):
        ip, port = g(d, "DestAddress"), g(d, "DestPort")
        return [("NET_CONNECT", hp(g(d, "ProcessID", "ProcessId")), ("N", f"{ip}:{port}") if ip else None)]
    if eid in (5140, 5145, 5142, 5143, 5144):
        return [("NET_CONNECT", ("N", g(d, "IpAddress") or "?"), F(g(d, "ShareName", "RelativeTargetName")))]
    if eid in (4697, 4698, 4699, 4700, 4701, 4702):
        return [("SERVICE_TASK", U(g(d, "SubjectUserName")) or H, F(g(d, "ServiceFileName", "TaskName", "ServiceName")))]
    if eid in (5136, 5137, 5139, 5141):   # S4 addition: directory-service object changes -> OBJ_ACCESS
        u = g(d, "SubjectUserName")
        return [("OBJ_ACCESS", ("P", f"{host}|u:{u.lower()}") if u else None, F(g(d, "ObjectDN")))]
    if eid in (4946, 4947, 4948, 4950):   # S4 addition: firewall-rule changes -> SERVICE_TASK (H -> rule)
        v = g(d, "RuleName", "RuleId")
        return [("SERVICE_TASK", H, ("F", "fwrule:" + v.lower()) if v else None)]
    if eid in (4720, 4722, 4723, 4724, 4725, 4726, 4728, 4732, 4738, 4740, 4756, 4767, 4781, 4798, 4799, 4741, 4742, 4743):
        return [("ACCOUNT", U(g(d, "SubjectUserName")), U(g(d, "TargetUserName", "NewTargetUserName", "OldTargetUserName")))]
    return []

def powershell_rules(eid, d, host, exec_pid):
    proc = ("P", f"{host}|{exec_pid}") if exec_pid else ("P", f"{host}|ps")
    if eid in (4103, 4104, 800, 4105, 4106): return [("SCRIPT", proc, ("C", "PowerShell"))]
    if eid in (400, 403, 40961, 40962, 53504, 600): return [("SCRIPT_HOST", proc, ("C", "PowerShell"))]
    return []

def system_rules(eid, d, host):
    if eid in (104, 6005, 6006, 6008, 1100, 1101): return [("LOG_CONTROL", ("H", host), ("C", "System"))]
    if eid in (7045, 7036, 7040, 7034, 7031):
        v = g(d, "ImagePath", "param1", "ServiceName")
        return [("SERVICE_TASK", ("H", host), ("F", norm_path(v)) if v else None)]
    return []

def chan_of(c, fallback):
    c = c or ""; cl = c.lower()
    if "sysmon" in cl: return "Sysmon"
    if cl == "security": return "Security"
    if "powershell" in cl: return "PowerShell"
    if cl == "system": return "System"
    return fallback if not c else "Other"

def parse_time(s):
    s = s.strip().rstrip("Z")
    if "." in s:
        a, b = s.split(".", 1); s = a + "." + b[:6]
    try:
        return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None

# ---- record readers ---------------------------------------------------------------------------------------------
def enc_of(path):
    with open(path, "rb") as fh: b = fh.read(2)
    return "utf-16" if b in (b"\xff\xfe", b"\xfe\xff") else "utf-8"

def xml_records(path):
    """Yield (eid, time, channel, host, exec_pid, record_id, data) from an XML event log, streaming
    (UTF-8, or UTF-16 with a byte-order mark as written by wevtutil in the D5 exports)."""
    buf = []
    with open(path, "r", encoding=enc_of(path), errors="replace") as fh:
        for line in iter(lambda: fh.read(1 << 20), ""):
            buf.append(line)
            if "</Event>" in line:
                parts = "".join(buf).split("</Event>")
                for rec in parts[:-1]:
                    me, mt = RX_EID.search(rec), RX_TIME.search(rec)
                    if not (me and mt): continue
                    mc, mh, mx, mr = RX_CHAN.search(rec), RX_HOST.search(rec), RX_EXEC.search(rec), RX_RID.search(rec)
                    yield (int(me.group(1)), parse_time(mt.group(1)), mc.group(1) if mc else "",
                           mh.group(1).lower() if mh else "?", mx.group(1) if mx else None,
                           int(mr.group(1)) if mr else -1, dict(RX_DATA.findall(rec)))
                buf = [parts[-1]] if parts[-1].strip() else []

# classic text exports: message labels -> XML Data names (only the fields the rules read)
TXT_ALIAS = {"New Process ID": "NewProcessId", "New Process Name": "NewProcessName", "Creator Process ID": "ProcessId",
             "Process ID": "ProcessId", "Object Name": "ObjectName", "Object Type": "ObjectType",
             "Destination Address": "DestAddress", "Destination Port": "DestPort", "Source Address": "IpAddress",
             "Share Name": "ShareName", "Relative Target Name": "RelativeTargetName", "Service File Name": "ServiceFileName",
             "Task Name": "TaskName", "Service Name": "ServiceName"}

def txt_records(path):
    """Yield records from classic 'MM/DD/YYYY hh:mm:ss AM' key=value exports (times taken as UTC; stated)."""
    def emit(lines):
        hdr, data, section, acct = {}, {}, "", []
        in_msg = False
        for ln in lines[1:]:
            if not in_msg and "=" in ln and not ln.startswith((" ", "\t")):
                k, v = ln.split("=", 1); hdr[k.strip()] = v.strip()
                if k.strip() == "Message": in_msg = True
                continue
            s = ln.rstrip("\n")
            if s and not s.startswith(("\t", " ")) and s.endswith(":"): section = s[:-1].strip(); continue
            m = RX_KV.match(s)
            if m:
                k, v = m.group(1).strip(), m.group(2)
                data.setdefault(k, v)  # Sysmon messages use the XML names directly (Image, ProcessGuid, ...)
                if k in TXT_ALIAS: data.setdefault(TXT_ALIAS[k], v)
                if k == "Account Name":
                    acct.append((section, v))
        for sec, v in acct:
            if "Target" in sec or "New Logon" in sec: data.setdefault("TargetUserName", v)
            else: data.setdefault("SubjectUserName", v)
        mm = RX_TXT_START.match(lines[0])
        mo, dd, yy, hh, mi, ss, ap = mm.groups(); hh = int(hh) % 12 + (12 if ap == "PM" else 0)
        t = datetime(int(yy), int(mo), int(dd), hh, int(mi), int(ss), tzinfo=timezone.utc).timestamp()
        try: eid = int(hdr.get("EventCode", "-1"))
        except ValueError: eid = -1
        try: rid = int(hdr.get("RecordNumber", "-1"))
        except ValueError: rid = -1
        return (eid, t, hdr.get("LogName", ""), hdr.get("ComputerName", "?").lower(), data.get("ProcessId"), rid, data)
    cur = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if RX_TXT_START.match(line):
                if cur: yield emit(cur)
                cur = [line]
            elif cur:
                cur.append(line)
    if cur: yield emit(cur)

def json_zip_records(path):
    """D3 (OTRF Security-Datasets): JSON-lines event exports inside .zip archives, read in memory with zipfile."""
    import json, zipfile
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.lower().endswith(".json"): continue
            with z.open(name) as fh:
                for line in fh:
                    try: d = json.loads(line)
                    except ValueError: continue
                    try: eid = int(str(d.get("EventID", "-1")))
                    except ValueError: continue
                    ts = d.get("TimeCreated") or d.get("@timestamp") or d.get("EventTime")
                    t = parse_time(str(ts)) if ts else None
                    try: rid = int(d.get("RecordNumber", d.get("EventRecordID", -1)))
                    except (TypeError, ValueError): rid = -1
                    xp = d.get("ExecutionProcessID"); xp = str(xp) if xp not in (None, "") else None
                    yield (eid, t, str(d.get("Channel", "")), str(d.get("Hostname", d.get("host", "?"))).lower(), xp, rid,
                           {k: str(v) for k, v in d.items() if isinstance(v, (str, int, float))})

def evtx_records(path):
    """D5 (PROVCON): binary .evtx files rendered to event XML by the python-evtx library, then parsed as XML."""
    from Evtx.Evtx import Evtx
    with Evtx(path) as log:
        for rec in log.records():
            try: x = rec.xml()
            except Exception: continue
            me, mt = RX_EID.search(x), RX_TIME.search(x)
            if not (me and mt): continue
            mc, mh, mx, mr = RX_CHAN.search(x), RX_HOST.search(x), RX_EXEC.search(x), RX_RID.search(x)
            yield (int(me.group(1)), parse_time(mt.group(1)), mc.group(1) if mc else "", mh.group(1).lower() if mh else "?",
                   mx.group(1) if mx else None, int(mr.group(1)) if mr else -1, dict(RX_DATA.findall(x)))

def records_of(path):
    lp = path.lower()
    if lp.endswith(".zip"): return json_zip_records(path), "json"
    if lp.endswith(".evtx"): return evtx_records(path), "evtx"
    return (xml_records(path), "xml") if is_xml(path) else (txt_records(path), "txt")

def is_xml(path):
    with open(path, "r", encoding=enc_of(path), errors="replace") as fh:
        return "<Event" in fh.read(8000)

# ---- one incident -------------------------------------------------------------------------------------------------
def build_incident(args):
    inc_id, files, root, out_dir, key = args
    global KEY
    KEY = key
    nodes = {}            # (type, raw key) -> index
    ntype, nattr1, nattr2, ntoken = [], [], [], []
    E = []                # (t, etype, src, dst, chan, eid, rid)
    unmapped = collections.Counter(); events = 0; n_txt = 0
    def node(tk):
        t, k = tk
        idx = nodes.get(tk)
        if idx is None:
            idx = len(ntype); nodes[tk] = idx
            ntype.append(NT[t])
            if t == "F": a1, a2 = file_attr(k)
            elif t == "R": a1, a2 = reg_attr(k)
            elif t == "N": a1, a2 = net_attr(k)
            elif t == "U": a1, a2 = user_attr(k)
            elif t == "C": a1, a2 = CH.get(k, 0) + 1, 0
            else: a1, a2 = 0, 0
            nattr1.append(a1); nattr2.append(a2); ntoken.append("")
        return idx
    for fr in files:
        p = os.path.join(root, fr["file"])
        if not os.path.isfile(p): continue
        recs, fmt = records_of(p); n_txt += (fmt == "txt")
        for eid, t, chan, host, xpid, rid, d in recs:
            if t is None: continue
            events += 1
            ch = chan_of(chan, fr["channel"])
            if ch == "Sysmon": rules = sysmon_rules(eid, d, host)
            elif ch == "Security": rules = security_rules(eid, d, host)
            elif ch == "PowerShell": rules = powershell_rules(eid, d, host, xpid)
            elif ch == "System": rules = system_rules(eid, d, host)
            else: rules = []
            rules = [r for r in rules if r[1] and r[2] and r[1][1] and r[2][1]]
            if not rules:
                unmapped[(ch, eid)] += 1; continue
            for etype, s, dd in rules:
                si, di = node(s), node(dd)
                if etype == "EXEC":   # process token = executable basename (vocabulary fitted on training data only)
                    ntoken[si] = (dd[1] or "").rsplit("\\", 1)[-1][:64]
                E.append((t, ET[etype], si, di, CH.get(ch, 0), eid, rid))
    # pseudonymise node identities (raw keys are dropped here)
    keys = [None] * len(ntype)
    for (t, k), i in nodes.items():
        keys[i] = pseudo(t, k)
    E.sort(key=lambda e: e[0])
    arr = np.array(E, dtype=np.float64).reshape(-1, 7)
    np.savez_compressed(os.path.join(out_dir, f"{inc_id}.npz"),
        node_type=np.array(ntype, np.int8), node_a1=np.array(nattr1, np.int8), node_a2=np.array(nattr2, np.int8),
        node_token=np.array(ntoken, dtype="U64"), node_pseudo=np.array(keys, dtype="U16"),
        edge_t=arr[:, 0], edge_type=arr[:, 1].astype(np.int8), edge_src=arr[:, 2].astype(np.int32),
        edge_dst=arr[:, 3].astype(np.int32), edge_chan=arr[:, 4].astype(np.int8), edge_eid=arr[:, 5].astype(np.int32),
        edge_rid=arr[:, 6].astype(np.int64))
    dedup = len({(int(r[1]), int(r[2]), int(r[3])) for r in arr}) if len(arr) else 0
    return {"incident_id": inc_id, "events": events, "mapped_events": events - sum(unmapped.values()),
            "edges_raw": len(arr), "edges_dedup": dedup, "nodes": len(ntype), "text_files": n_txt,
            "t_first": float(arr[0, 0]) if len(arr) else "", "t_last": float(arr[-1, 0]) if len(arr) else "",
            "channels_seen": ";".join(sorted({fr["channel"] for fr in files})),
            "unmapped_top": ";".join(f"{c}:{e}:{n}" for (c, e), n in unmapped.most_common(5))}

def main():
    flist, root, keyf, out_dir, summ = sys.argv[1:6]
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    key = open(keyf, "rb").read()
    os.makedirs(out_dir, exist_ok=True)
    inc = collections.OrderedDict()
    for r in csv.DictReader(open(flist, encoding="utf-8")):
        inc.setdefault(r["incident_id"], []).append(r)
    sizes = {i: sum(os.path.getsize(os.path.join(root, f["file"])) for f in fs if os.path.isfile(os.path.join(root, f["file"]))) for i, fs in inc.items()}
    jobs = [(i, fs, root, out_dir, key) for i, fs in sorted(inc.items(), key=lambda x: -sizes[x[0]])]
    rows = []
    with Pool(procs) as pool:
        for k, res in enumerate(pool.imap_unordered(build_incident, jobs, chunksize=1)):
            rows.append(res)
            if k % 50 == 0: print(k, res["incident_id"], res["events"], flush=True)
    rows.sort(key=lambda r: r["incident_id"])
    with open(summ, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("incidents", len(rows), "events", sum(r["events"] for r in rows), "mapped", sum(r["mapped_events"] for r in rows))

if __name__ == "__main__":
    main()
