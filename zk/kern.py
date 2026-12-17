"""NVRTC (CuPy) kernel compilation with caching, and launch helpers that take
torch tensors."""
import os
import contextlib
import hashlib
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_INC = os.path.join(_HERE, "cuda")
_CACHE = {}


def _inc_digest():
    h = hashlib.sha1()
    for f in sorted(os.listdir(_INC)):
        if f.endswith(".cuh"):
            with open(os.path.join(_INC, f), "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


_INC_TAG = f"// headers {_inc_digest()}\n"


def _stable_inc():
    """The headers copied once to a directory named by their contents (~/.cache/sable/cuda_inc/<digest>): the
    -I path is part of CuPy's cache key, so with the checkout's own path every second checkout would
    recompile every kernel.  ZK_INC_STABLE=0: the checkout's directory."""
    if os.environ.get("ZK_INC_STABLE", "1") == "0":
        return _INC
    files = sorted(f for f in os.listdir(_INC) if f.endswith((".cuh", ".h")))
    h = hashlib.sha1()
    for f in files:
        with open(os.path.join(_INC, f), "rb") as fh:
            h.update(f.encode() + b"\0" + fh.read())
    root = os.environ.get("ZK_INC_DIR", os.path.join(os.path.expanduser("~"), ".cache", "sable", "cuda_inc"))
    d = os.path.join(root, h.hexdigest()[:20])
    if not os.path.isdir(d):                          # written whole, then renamed (concurrent processes agree)
        import shutil
        import tempfile
        os.makedirs(root, exist_ok=True)
        tmp = tempfile.mkdtemp(dir=root)
        for f in files:
            shutil.copy2(os.path.join(_INC, f), tmp)
        try:
            os.rename(tmp, d)
        except OSError:                               # another process got there first
            shutil.rmtree(tmp, ignore_errors=True)
    return d


_INC_C = _stable_inc()


def cuda_arch():
    """Target architecture of the compiled kernels: SABLE_CUDA_ARCH (e.g. sm_120), else the current
    device's compute capability.  Sable is developed and tested on sm_120 (RTX PRO 6000 Blackwell)."""
    arch = os.environ.get("SABLE_CUDA_ARCH")
    if not arch:
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm_{major}{minor}"
    return arch


FAST_LONG = [0]          # while > 0, sources longer than FAST_LONG[0] chars build in fast-compile mode


@contextlib.contextmanager
def fast_long(chars=64 << 10):
    """Build every kernel source longer than chars in fast-compile mode (the recursive verifier's
    domains: long generated sources, where full optimization takes up to an hour per kernel)."""
    old = FAST_LONG[0]
    FAST_LONG[0] = chars
    try:
        yield
    finally:
        FAST_LONG[0] = old


def _prepare(src, D, fast, tr_p2=None):
    """(full source, NVRTC options, cache key) of a kernel source, as compile_module builds it (tr_p2: the
    transcript hash flag, default this process's ZK_HASH mode)."""
    fast = fast or (FAST_LONG[0] > 0 and len(src) > FAST_LONG[0])
    src = _INC_TAG + src
    from .mhash import TR_P2
    TR_P2 = TR_P2 if tr_p2 is None else bool(tr_p2)
    key = (hashlib.sha1(src.encode()).hexdigest(), D, bool(os.environ.get("ZK_F4INLINE")), fast, TR_P2)
    opts = ("-std=c++17", f"--gpu-architecture={cuda_arch()}", f"-I{_INC_C}", f"-DEXT_D={D}",
            "--use_fast_math", "-default-device", "-DF8_NOINLINE") + \
        (("-DF4_INLINE",) if os.environ.get("ZK_F4INLINE") else ()) + ((f"-Ofc={os.environ.get('ZK_OFC', 'min')}",) if fast else ()) + \
        (("-DTR_P2",) if TR_P2 else ())
    return src, opts, key


def compile_module(src, D, name_hint="k", fast=False):
    """fast: NVVM fast-compile mode (about 10x quicker to build, slower code); for kernels
    whose launches are small, e.g. sumchecks over per-row domains."""
    import cupy as cp

    src, opts, key = _prepare(src, D, fast)
    fast = key[3]
    if key in _CACHE:
        return _CACHE[key]
    pend = _PEND.pop(key, None)
    t0 = None
    if _CLOG:
        import time
        t0 = time.time()
    if pend is not None:                    # being built by a prefetch process: wait, then a disk-cache load
        pend.wait()
    lk = None
    if pend is None and not os.path.exists(_marker(src, opts)):
        lk = _build_lock(src, opts)         # another process (a rank) building it: wait, then a disk-cache load
    try:
        m = cp.RawModule(code=src, options=opts, name_expressions=None)
        m.compile()
        _mark(src, opts)
    finally:
        if lk is not None:
            lk.close()
    _manifest(src, D, fast, key[4])
    if _CLOG:                               # ZK_COMPILE_LOG: time each NVRTC compile (or disk-cache load)
        import json
        import time
        with open(_CLOG, "a") as f:
            f.write(json.dumps(dict(t=round(time.time(), 1), secs=round(time.time() - t0, 3), chars=len(src),
                                    fast=fast, D=D, sha=key[0][:12], hint=name_hint, opts=list(opts),
                                    prefetched=pend is not None)) + "\n")
        if os.environ.get("ZK_COMPILE_DUMP"):    # the sources, for offline compile experiments
            d = os.environ["ZK_COMPILE_DUMP"]
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"{key[0][:12]}.cu"), "w") as f:
                f.write(src)
    _CACHE[key] = m
    return m


# ------------------------------------------------------------------ kernel manifest
# Every kernel a run compiles is kept (its source without the header tag, D, fast, the TR_P2 flag) in ~/.cache/sable/kernel_manifest
# (ZK_KMANIFEST=0: off); scripts/precompile.py builds the missing ones in parallel after a code change.
_MAN = [None]


def _manifest(full, D, fast, p2=False):
    if os.environ.get("ZK_KMANIFEST", "1") == "0":
        return
    if _MAN[0] is None:
        _MAN[0] = os.environ.get("ZK_KMANIFEST_DIR", os.path.join(os.path.expanduser("~"), ".cache", "sable",
                                                                  "kernel_manifest"))
        os.makedirs(_MAN[0], exist_ok=True)
    raw = full[len(_INC_TAG):] if full.startswith(_INC_TAG) else full
    tag = f"{D}|{int(bool(fast))}|" + ("p2|" if p2 else "")      # BLAKE3 entries keep names without the p2 tag
    name = hashlib.sha1(tag.encode() + raw.encode()).hexdigest()[:24]
    f = os.path.join(_MAN[0], name + ".cu")
    if not os.path.exists(f):
        tmp = f"{f}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            fh.write(f"// D={D} fast={int(bool(fast))} p2={int(bool(p2))}\n" + raw)
        os.replace(tmp, f)


def manifest_items(d=None):
    """[(source, D, fast, p2)] of the manifest (newest first); p2 None for entries written before it was kept."""
    d = d or os.environ.get("ZK_KMANIFEST_DIR", os.path.join(os.path.expanduser("~"), ".cache", "sable",
                                                              "kernel_manifest"))
    out = []
    for f in sorted((x for x in os.listdir(d) if x.endswith(".cu")), key=lambda x: -os.path.getmtime(os.path.join(d, x))):
        with open(os.path.join(d, f)) as fh:
            head, _, raw = fh.read().partition("\n")
        kv = dict(t.split("=") for t in head[3:].split())
        out.append((raw, int(kv["D"]), bool(int(kv["fast"])), bool(int(kv["p2"])) if "p2" in kv else None))
    return out


# ------------------------------------------------------------------ parallel precompile
# prefetch(): kernels a caller will need soon are compiled in child processes (NVRTC holds the GIL for part of a
# compile, so threads do not scale), which fill CuPy's disk cache; compile_module waits for a pending child and
# then loads from the disk cache.  A marker per built kernel (in the CuPy cache directory, so clearing that
# directory clears the markers) keeps warm runs from spawning anything.  ZK_PREFETCH=0 turns this off.
_PEND = {}
_ONE = ("import sys, json, cupy as cp\n"
        "cp.RawModule(code=open(sys.argv[1]).read(), options=tuple(json.loads(sys.argv[2]))).compile()\n")


def _cache_dir():
    return os.environ.get("CUPY_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cupy", "kernel_cache"))


def _marker(src, opts):
    return os.path.join(_cache_dir(), "zk_built", hashlib.sha1((src + "\0" + "\0".join(opts)).encode()).hexdigest())


def _build_lock(src, opts):
    """An exclusive lock per kernel (a file next to its marker), so that processes needing the same new kernel
    (the ranks of a distributed proof) build it once: the first builds, the others wait and load it from CuPy's
    disk cache (a 45-layer 4K main proof had up to 8 ranks building each long new kernel for ~2 min at once).
    ZK_BUILD_LOCK=0: off.  The lock goes with the process (a crashed builder releases it)."""
    if os.environ.get("ZK_BUILD_LOCK", "1") == "0":
        return None
    import fcntl
    f = _marker(src, opts) + ".lock"
    os.makedirs(os.path.dirname(f), exist_ok=True)
    fh = open(f, "a")
    fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def _mark(src, opts):
    f = _marker(src, opts)
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        open(f, "w").close()


def prefetch(items):
    """Start building the kernels items [(src, D, fast)] in parallel child processes (those not built yet);
    at least two, else nothing is gained over building in place."""
    if os.environ.get("ZK_PREFETCH", "1") == "0":
        return 0
    import json
    import subprocess
    import sys
    import tempfile
    todo = {}
    for src, D, fast in items:
        full, opts, key = _prepare(src, D, fast)
        if key in _CACHE or key in _PEND or key in todo or os.path.exists(_marker(full, opts)):
            continue
        todo[key] = (full, opts)
    if len(todo) < 2:
        return 0
    d = tempfile.mkdtemp(prefix="zkpf_")
    for i, (key, (full, opts)) in enumerate(todo.items()):
        fn = os.path.join(d, f"{i}.cu")
        with open(fn, "w") as f:
            f.write(full)
        _PEND[key] = subprocess.Popen([sys.executable, "-c", _ONE, fn, json.dumps(list(opts))],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return len(todo)


_CLOG = os.environ.get("ZK_COMPILE_LOG")


class _Ring:
    """Pinned staging ring for small uploads.  Two halves; the copies from a half are queued
    on the current stream, an event is recorded when the ring leaves the half, and the half is
    reused only after that event has completed."""
    SIZE = 32 << 20

    def __init__(self):
        self.buf = torch.empty(self.SIZE, dtype=torch.uint8, pin_memory=True)
        self.np = self.buf.numpy()
        self.cur, self.off = 0, 0
        self.ev = [None, None]

    def put(self, a):
        n, half = a.nbytes, self.SIZE // 2
        if n == 0 or n > half:
            return None
        o = (self.off + 255) & ~255
        if o + n > (self.cur + 1) * half:
            self.ev[self.cur] = torch.cuda.Event()
            self.ev[self.cur].record()
            self.cur = 1 - self.cur
            if self.ev[self.cur] is not None:
                self.ev[self.cur].synchronize()
            o = self.cur * half
        self.np[o:o + n] = a.view(np.uint8).reshape(-1)
        self.off = o + n
        return self.buf[o:o + n]


_RING = []


# During a CUDA-graph capture (zk/graph.py): a list that keeps every staging buffer alive, since
# the captured copies read their pinned source again on every replay.
CAPTURE = None


def h2d(a):
    """numpy array -> CUDA tensor without a stream sync (pinned staging copy)."""
    a = np.ascontiguousarray(a)
    if CAPTURE is not None:
        src = torch.from_numpy(a.copy()).pin_memory()
        CAPTURE.append(src)
        return src.to("cuda", non_blocking=True)
    if not _RING:
        _RING.append(_Ring())
    src = _RING[0].put(a)
    if src is None:
        return torch.from_numpy(a).pin_memory().to("cuda", non_blocking=True)
    out = torch.empty(a.shape, dtype=torch.from_numpy(a[:0].reshape(-1)).dtype, device="cuda")
    out.view(torch.uint8).reshape(-1).copy_(src, non_blocking=True)
    return out


def ptr(t):
    """Raw device pointer of a torch tensor (or None -> 0)."""
    if t is None:
        return np.uint64(0)
    return np.uint64(t.data_ptr())


def i64(v):
    return np.int64(v)


def i32(v):
    return np.int32(v)


def launch(fn, grid, block, args, smem=0):
    fn(grid if isinstance(grid, tuple) else (grid,),
       block if isinstance(block, tuple) else (block,), tuple(args), shared_mem=smem)


def file_module(fname, D, extra=""):
    with open(os.path.join(_INC, fname)) as f:
        src = f.read()
    return compile_module(extra + src, D, fname)
