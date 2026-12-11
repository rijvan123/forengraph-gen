# Project : ForenGraph-GEN: Generative Temporal Heterogeneous Graph Intelligence for End-to-End Malware Evidence Reconstruction
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/forengraph-gen
# Archive : https://doi.org/10.5281/zenodo.25079281
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""ledger.py - forensic evidence ledger (DR1, equations (1)-(3)).
* item digest d_i = SHA-256(bytes of item i); hash chain h_i = SHA-256(h_{i-1} || entry_i), h_0 = 32 zero bytes;
* Merkle root over each batch of B = 256 entry hashes (duplicated last leaf when odd);
* every batch root is time-stamped with the local clock and signed with a local Ed25519 key (no RFC 3161 service:
  the signature proves order and integrity, not absolute time to a third party);
* two stores: 'acquired' (immutable inputs) and 'derived' (graphs, masks, reconstructions), each its own chain.
API: Ledger(path, store).append(kind, ref, digest, meta) ; .close() ; verify(path, pubkey) re-checks chain, roots and
signatures. Entries are JSON lines; the private key file is kept outside the released package."""
import hashlib, json, os, time
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives import serialization

B = 256

def sha256_file(path, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(bufsize), b""): h.update(chunk)
    return h.hexdigest()

def merkle_root(leaves):
    level = [bytes.fromhex(x) for x in leaves]
    if not level: return "0" * 64
    while len(level) > 1:
        if len(level) % 2: level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()

def load_or_make_key(path):
    if os.path.exists(path):
        return serialization.load_pem_private_key(open(path, "rb").read(), password=None)
    k = Ed25519PrivateKey.generate()
    open(path, "wb").write(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    os.chmod(path, 0o600)
    return k

class Ledger:
    def __init__(self, path, store, key_path):
        self.path, self.store, self.key = path, store, load_or_make_key(key_path)
        self.prev, self.n, self.batch = "0" * 64, 0, []
        if os.path.exists(path):  # resume an existing chain
            for line in open(path):
                e = json.loads(line)
                if e["rec"] == "entry": self.prev, self.n = e["h"], e["seq"] + 1; self.batch.append(e["h"])
                else: self.batch = []
        self.fh = open(path, "a")
    def append(self, kind, ref, digest, meta=None):
        body = {"rec": "entry", "seq": self.n, "store": self.store, "kind": kind, "ref": ref, "sha256": digest,
                "meta": meta or {}, "t_local": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        h = hashlib.sha256(bytes.fromhex(self.prev) + json.dumps(body, sort_keys=True).encode()).hexdigest()
        body["h_prev"], body["h"] = self.prev, h
        self.fh.write(json.dumps(body, sort_keys=True) + "\n")
        self.prev, self.n = h, self.n + 1; self.batch.append(h)
        if len(self.batch) == B: self._seal()
        return h
    def _seal(self):
        root = merkle_root(self.batch); ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        sig = self.key.sign(bytes.fromhex(root) + ts.encode()).hex()
        self.fh.write(json.dumps({"rec": "batch", "store": self.store, "last_seq": self.n - 1, "leaves": len(self.batch),
                                  "merkle_root": root, "t_local": ts, "sig_ed25519": sig}) + "\n")
        self.batch = []
    def close(self):
        if self.batch: self._seal()
        self.fh.close()
    def public_key_pem(self):
        return self.key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()

def verify(path, pub_pem):
    """Re-check every chain link, Merkle root and signature; returns (entries, batches, errors)."""
    pub = serialization.load_pem_public_key(pub_pem.encode())
    prev, leaves, n, nb, errors = "0" * 64, [], 0, 0, []
    for line in open(path):
        e = json.loads(line)
        if e["rec"] == "entry":
            body = {k: v for k, v in e.items() if k not in ("h", "h_prev")}
            h = hashlib.sha256(bytes.fromhex(prev) + json.dumps(body, sort_keys=True).encode()).hexdigest()
            if e["h_prev"] != prev or e["h"] != h: errors.append(e["seq"])
            prev = e["h"]; leaves.append(h); n += 1
        else:
            nb += 1
            if merkle_root(leaves) != e["merkle_root"]: errors.append(f"root@{e['last_seq']}")
            try: pub.verify(bytes.fromhex(e["sig_ed25519"]), bytes.fromhex(e["merkle_root"]) + e["t_local"].encode())
            except Exception: errors.append(f"sig@{e['last_seq']}")
            leaves = []
    return n, nb, errors
