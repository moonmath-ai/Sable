"""The identity of the code that made a per-shape cache (a layer-1 record, a skeleton, an outer preparation, a kept
verification key or statement map): sha256 of the source files of the zk package and of the pipeline scripts.  A
cache made by other code is refused (check): kept by name only, a preparation from before a circuit change would
assemble the other circuit, and its key would describe it.  ZK_ALLOW_STALE=1 skips the check
(debugging only).

The identity also covers the process's ZK_* settings, except those listed in HARMLESS (logs, paths, memory budgets,
threads, compile options, and the GPU / host build switches, whose outputs the tests check to be byte-identical):
a setting that changes a circuit (ZK_ALG_CONST_OK, ZK_LOGUP_GRIND, ZK_LAYER_MERGE, the hashes, ...) must not let a
cache made under it pass as one made without it.  Unknown settings are included, so a setting
missing from HARMLESS makes caches refuse to load and cannot pass silently."""
import hashlib
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SCRIPTS = ("scripts/layer1_cached.py", "scripts/outer_cached.py")
_EXT = (".py", ".cu", ".cpp", ".c", ".h", ".cuh")
HARMLESS = frozenset("""
ZK_ALLOW_STALE ZK_WD_SILENT
ZK_FANOUT_EXACT ZK_WRITERS_THREADS
ZK_L1GPU ZK_L1PREP ZK_L1RESIDENT ZK_L1STORE ZK_OUTPREP ZK_OUTGPU ZK_B3GPU ZK_P2PAR ZK_VKCHECK ZK_PYVERIFY
ZK_P2THREADS ZK_PREFETCH ZK_COMPILE_DUMP ZK_COMPILE_LOG ZK_OFC ZK_F4INLINE
ZK_NVTX ZK_SCLOG ZK_VERBOSE ZK_MEMLOG ZK_LAYERLOG ZK_GRAPHLOG ZK_DOMLOG ZK_PCSLOG ZK_TIMESYNC ZK_RTIME ZK_TRACK
ZK_STASH_GB ZK_STASH_L ZK_GPCS_G ZK_KEEPTREES ZK_KEEPDROP ZK_ATTB ZK_EXP_SPARSE_RS
""".split())
_ID = []


def settings():
    """The ZK_* settings of this process that enter the code identity: name=value, sorted."""
    return sorted(f"{k}={v}" for k, v in os.environ.items() if k.startswith("ZK_") and k not in HARMLESS)


def code_id():
    if not _ID:
        h = hashlib.sha256()
        files = []
        for dp, _, fs in os.walk(os.path.join(_ROOT, "zk")):
            files += [os.path.join(dp, f) for f in fs if f.endswith(_EXT)]
        files += [os.path.join(_ROOT, s) for s in _SCRIPTS if os.path.exists(os.path.join(_ROOT, s))]
        for p in sorted(files):
            h.update(os.path.relpath(p, _ROOT).encode() + b"\0")
            with open(p, "rb") as f:
                h.update(hashlib.sha256(f.read()).digest())
        for kv in settings():
            h.update(b"env\0" + kv.encode() + b"\0")
        _ID.append(h.hexdigest()[:16])
    return _ID[0]


def check(found, what):
    """Raise if the cache's code identity found differs from this code's."""
    if os.environ.get("ZK_ALLOW_STALE") == "1":
        if found != code_id():
            import sys
            print(f"WARNING: ZK_ALLOW_STALE=1: using {what} made by other code ({found}, this code {code_id()}); "
                  "not for measurements or released keys", file=sys.stderr, flush=True)
        return
    if found != code_id():
        raise RuntimeError(f"{what} was made by other code ({found}, this code {code_id()}): remake it")


def write(dirpath):
    with open(os.path.join(dirpath, "codeid"), "w") as f:
        f.write(code_id() + "\n")


def check_dir(dirpath, what):
    p = os.path.join(dirpath, "codeid")
    check(open(p).read().strip() if os.path.exists(p) else None, what)


_GUARDED = set()


def guard_dir(d, what):
    """Per-shape arrays in directory d are this code's: stamp d when it is new (before any array is written), check
    it when it exists.  A non-empty directory without a stamp is refused (its arrays
    may come from other code, e.g. a first build that stopped before the skeleton's stamp)."""
    d = os.path.abspath(d)
    if d in _GUARDED:
        return
    p = os.path.join(d, "codeid")
    if os.path.exists(p):
        check(open(p).read().strip(), what)
    else:
        if os.path.isdir(d) and os.listdir(d):
            check(None, what)
        os.makedirs(d, exist_ok=True)
        write(d)
    _GUARDED.add(d)
