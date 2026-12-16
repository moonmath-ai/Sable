"""Global multilinear PCS (profile O): rate-1/2 RS over KoalaBear, cosets of 4,
BLAKE3 Merkle subtrees with caps, one mixed-length BaseFold for the whole proof.

A unit (commitment group) holds base-field tensors of K blocks x 2^c0.  Each
block is split into columns of at most 2^CMAX entries; columns are grouped by
size class c = clamp(c0, CMIN, CMAX).  Per (unit, class), the codewords of all
columns form one tree whose leaf l holds symbols 4l..4l+3 of every column:
BLAKE3 of the bytes for <= 64 columns, else a hash chain over 64-column chunk
digests.  Each tree sends its cap (CAPLOG levels below the root).  With ZK_HASH=poseidon2
(zk/mhash.py) the same trees hash with Poseidon2 over the field elements.

Passes (the prover recomputes the tensors in P3, P4 and P5):
  P1 commit: caps.
  P2 open (per unit, once its claims are known): per class, one sumcheck in Fq
     reduces the unit's claims to a point rho; f_k(rho) is sent for every column;
     alpha'_k in Fo; g = sum alpha'_k f_k, y = g(rho).
  finish:
     lambda in Fo per (unit, class); a sumcheck in Fo over NV global variables
       sum_x sum_t lambda_t eq(rho_t, x_c) g_t(x_c),  x_c = x[NV - c:],
     whose claim is sum_t 2^(NV - c) lambda_t y_t.  The prover runs its first NLOW
     rounds on v_t = g_t(., rho_hi) (kept from P2), then (P3) recomputes
     w_t = g_t(r_lo, .) for the rest.  At the end the claim is
       sum_c H_c(r_c),  H_c = sum_{t in c} lambda_t eq(rho_t, r_c) g_t,
     a fixed combination of committed columns.
     P4: H_c.  BaseFold proves sum_c H_c(r_c) = V: sumcheck of eq(r, x) Phi(x),
       Phi(x) = sum_c H_c(x[NV - c:]); class c joins the folded codeword (and
       the folded table) at level NV - c; oracles at even levels below the
       final level NV - FLOG, whose message is sent in the clear.
     Grinding, QUERIES positions q in [0, 2^(NV-1)); class c opens leaf
       q >> (NV - c), oracle level L opens leaf q >> L.
     P5: leaves and paths of every tree."""
import os
import time
import numpy as np
import torch
import blake3
from .field import P
from . import kern, codec, rs, mhash
from .transcript import label_name
from .kern import ptr, i64, i32
from .ext import gops, _grid, NT
from .fe import fe, canon
from . import sumcheck as sc
from .sumcheck import Tab, FULL, ROW, COL
from .ext import dev as _dev

CMIN = 5
CMAX = 23
NLOW = 12
CAPLOG = 7
QUERIES = 177          # unique-decoding regime, rate 1/2: (3/4)^177 = 2^-73.46, with the 30-bit proof of work 103.4 bits
                       # (docs/zk/commitment-unique-decoding.md; no list factor)
GRIND = 30
FLOG = 5
# host memory for the combined columns g_t of P3, so that P4 combines them instead of rebuilding
# the witness (ZK_GPCS_G bytes; at most half of the available memory)
G_BUDGET = int(os.environ.get("ZK_GPCS_G", str(48 << 30)))
# keep the Merkle tree levels of committed units in host memory, so the query pass encodes only the
# queried tiles of each column and takes paths from them instead of re-hashing every leaf
KEEP_TREES = bool(int(os.environ.get("ZK_KEEPTREES", "1")))
# ... from level ZK_KEEPDROP up (2^-ZK_KEEPDROP of the memory): the query pass rebuilds the bottom
# levels of each query's subtree from the leaves of its tiles.  Qwen2.5-32B 8 layers, 16K: drop 5 / 8 /
# 11 / no kept trees 59.5 / 59.6 / 60.1 / 65.6 s; 64 layers at 16K need 8 (drop 5 exceeds 214 GiB host)
KEEP_DROP = int(os.environ.get("ZK_KEEPDROP", "8"))
CHUNK = 64
DQ, DO = 4, 8


class GPCSError(ValueError):
    """A commitment call or layout outside the properties (GP1)-(GP4) that the paper's commitment analysis reads
    from this code (the paper's commitment analysis, mixed lengths; docs/zk/setup-checks.md)."""


def final_level(NV, flog=FLOG):
    """L_f = N_G - FLOG: the level of the final message of an opening over NV variables."""
    return NV - flog


def oracle_levels(FL, start=0):
    """(GP4) The fold oracles' levels: the even levels 2, 4, ... below the final level FL."""
    return [L for L in range(2, FL, 2) if L > start]


def check_layout(classes):
    """(GP2), (GP4): an opening whose committed columns fall in size classes `classes` (columns of 2^c entries)
    has NV = max(classes) variables and final level L_f = NV - FLOG >= 2, and every class enters at a level
    L_c = NV - c <= L_f, i.e. c >= FLOG (a class above L_f would never be added to the folded word, and an opening
    with L_f < 2 has no fold oracle, outside the analysis).  Raises GPCSError; returns (NV, L_f).  Prover setup
    (layer.setup, over every unit of the proof) and both sides of finish() call it."""
    cs = sorted(set(int(c) for c in classes))
    if not cs:
        raise GPCSError("pcs: an opening without committed columns")
    NV = cs[-1]
    FL = final_level(NV)
    if FL < 2:
        raise GPCSError(f"pcs: final level L_f = NV - FLOG = {NV} - {FLOG} = {FL} < 2 (GP4)")
    bad = [c for c in cs if c < FLOG]
    if bad:
        raise GPCSError(f"pcs: classes {bad} enter at levels {[NV - c for c in bad]} above the final level {FL} "
                        f"(GP2: every class c >= FLOG = {FLOG})")
    return NV, FL


def check_fold_plan(NV, classes, FL, olv, join, start=0, flog=FLOG):
    """(GP2)-(GP4) on the plan _basefold folds by (prover and verifier): FL = L_f (check_layout), the oracles at the
    even levels below L_f (FL itself is no oracle level: at L_f the classes are added and the sum compared with the
    encoded final message, GP3), and join, {level: classes entering there}, places every class exactly once at
    level NV - c in [start, FL].  Raises GPCSError."""
    if not classes:                 # a single-length opening (zk/recur/zkpcs.py): no classes enter
        if FL != final_level(NV, flog) or FL < 2 or FL <= start:
            raise GPCSError(f"pcs: final level {FL} for {NV} variables, start {start} (GP4: L_f = NV - FLOG >= 2)")
    else:
        nv, fl = check_layout(classes)
        if nv != NV or fl != FL or flog != FLOG:
            raise GPCSError(f"pcs: NV {NV} / final level {FL} differ from the classes' {nv} / {fl} (GP4: L_f = NV - FLOG)")
    if list(olv) != oracle_levels(FL, start) or FL in olv:
        raise GPCSError(f"pcs: oracle levels {list(olv)} are not the even levels below the final level {FL} (GP4)")
    placed = sorted((L, c) for L, cs in join.items() for c in cs)
    if placed != sorted((NV - c, c) for c in classes) or any(not start <= L <= FL for L, _ in placed):
        raise GPCSError(f"pcs: class entry levels {placed} (GP2: each class once at NV - c <= L_f = {FL})")
RED_BYTES = 8 << 30
_KM = {}
SEG_HOOK = [None]       # the verifier's query checks call it per opened unit (zk/recur/segrec.py)
_ITW = {}
_NVTX = bool(os.environ.get("ZK_NVTX"))


class _nv:
    """NVTX range (ZK_NVTX) around a stage of the opening."""
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        if _NVTX:
            torch.cuda.nvtx.range_push(self.name)

    def __exit__(self, *a):
        if _NVTX:
            torch.cuda.nvtx.range_pop()


def _k(D):
    if D not in _KM:
        m = kern.file_module("gpcs.cu", D)
        _KM[D] = {n: m.get_function(n) for n in ("lincomb", "leaf_chunk", "cols_fold", "noncanon")}
    return _KM[D]


def on_dev(cs):
    """Columns on the GPU as int32 field values.  A unit's tensors may be held in host memory (moved a
    batch at a time) and narrowed to int8 / int16 signed representatives (GLM: glm._to_tenpool)."""
    out = []
    for c in cs:
        if c.is_cuda and c.dtype == torch.int32:
            out.append(c)
            continue
        # reduced mod P in one pass (a torch.cat of int8 and int32 field pieces is int32 with negatives)
        from .llm import f32
        out.append(f32(c if c.is_cuda else c.cuda(non_blocking=True)))
    return out


OPEN_CACHE = float(os.environ.get("ZK_OPEN_CACHE_GB", "16")) * 2 ** 30
EMPTY_BELOW = float(os.environ.get("ZK_EMPTY_BELOW_GB", "12")) * 2 ** 30   # free device memory below which an
                                                                          # opening releases torch's cache


def _stage(cols):
    """A unit's columns for its opening, which reads them more than once: host columns are copied to
    the GPU as stored (narrow) up to OPEN_CACHE bytes and the free memory less 8 GiB, the rest stay
    on the host (moved per use).  Returns (columns, bytes staged)."""
    out, nb = [], 0
    if any(not c.is_cuda for c in cols):
        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        budget = min(OPEN_CACHE, free - (8 << 30))
    for c in cols:
        b = c.numel() * c.element_size()
        if not c.is_cuda and nb + b <= budget:
            c = c.cuda(non_blocking=True)
            nb += b
        out.append(c)
    return out, nb


def _host_batches(cols, nbytes=1 << 30, maxn=1 << 14):
    """Index ranges of at most maxn columns whose converted copies (on_dev: host or narrow columns
    become new int32 device tensors) total at most nbytes; int32 device columns count nothing."""
    cost = lambda x: 0 if (x.is_cuda and x.dtype == torch.int32) else x.numel() * 4
    i, n = 0, len(cols)
    while i < n:
        j, b = i, 0
        while j < n and j - i < maxn and (j == i or b + cost(cols[j]) <= nbytes):
            b += cost(cols[j])
            j += 1
        yield i, j
        i = j


_LC_KIND = {torch.int32: 0, torch.int16: 1, torch.int8: 2}


def lincomb(acc, cols, coefs):
    """acc (D, m) += sum_k coefs[:, k] cols[k]; cols: int32 field tensors of length <= m (host or
    narrowed columns are moved / converted a batch at a time, on_dev)."""
    D, m = acc.shape
    f = _k(D)["lincomb"]
    dev = torch.is_tensor(coefs)     # device (D, n) coefficients
    co = coefs if dev else np.asarray(coefs, dtype=np.int64) % P
    for i in range(0, len(cols), 128):
        # narrow device columns are read as they are (no int32 copy); others through on_dev
        cs = [c if c.is_cuda and c.dtype in _LC_KIND and c.is_contiguous() else on_dev([c])[0]
              for c in cols[i:i + 128]]
        for c in cs:
            assert c.is_contiguous() and c.numel() <= m
        pt = kern.h2d(np.array([c.data_ptr() for c in cs], dtype=np.int64))
        ln = kern.h2d(np.array([c.numel() | (_LC_KIND[c.dtype] << 56) for c in cs], dtype=np.int64))
        cf = co[:, i:i + len(cs)].T.contiguous() if dev else \
            kern.h2d(np.ascontiguousarray(co[:, i:i + len(cs)].T).astype(np.uint32).view(np.int32))
        kern.launch(f, _grid(m), NT, [ptr(pt), ptr(ln), ptr(cf), i32(len(cs)),
                                      ptr(acc), i64(acc.stride(0)), i64(m)])
    return acc


class _HostPool:
    """Pinned host buffers for g_t, reused across proofs (pinning costs about 0.5 s per GiB, so it
    is paid once per process).  get() returns None when the budget is exhausted."""

    def __init__(self):
        self.free, self.used, self.total = {}, [], 0
        self.limit = None
        self.stream = None

    def begin(self):
        if self.limit is None:
            try:
                avail = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            except (ValueError, OSError):
                avail = 0
            self.limit = min(G_BUDGET, avail // 2) if avail else G_BUDGET
            self.stream = torch.cuda.Stream()

    def get(self, shape, force=False):
        lst = self.free.get(shape)
        if lst:
            t = lst.pop()
        else:
            need = int(np.prod(shape)) * 4
            if self.total + need > self.limit and not force:
                return None
            t = torch.empty(shape, dtype=torch.int32, pin_memory=True)
            self.total += need
        self.used.append(t)
        return t

    def release(self):
        for t in self.used:
            self.free.setdefault(tuple(t.shape), []).append(t)
        self.used = []


_POOL = _HostPool()


def _eq_rows(G, rows):
    """eq table (D, 2^k) of a point given as device rows (k, D); k = 0: the constant 1."""
    k = rows.shape[0]
    if k == 0:
        one = torch.zeros((G.D, 1), dtype=torch.int32, device=_dev())
        one[0] = 1
        return one
    from .sumcheck import eq_segments
    if k <= 14:
        return eq_segments(G, rows, [(0, k)], [0], 1 << k)
    return G.eq_table(rows.T.cpu().numpy().view(np.uint32).astype(np.int64))


def _eq_split(G, z, c):
    """eq(z, x) over c variables as two tables: COL over the low half, ROW over the high half
    (their product in the sumcheck program; no table of 2^c entries)."""
    from .lazy import Lz
    from .sumcheck import ROW, COL
    if isinstance(z, Lz):
        rows = z.dev.T.contiguous()
    else:
        zz = np.asarray(z, dtype=np.int64) % P
        rows = torch.from_numpy(zz.T.copy().astype(np.uint32).view(np.int32)).to(_dev())
    h = c // 2
    return [Tab(_eq_rows(G, rows[:h]), COL, h, shared=True), Tab(_eq_rows(G, rows[h:]), ROW, h, shared=True)]


def fold_cols(cols, e, Lo):
    """Columns (int32 base field, length <= H Lo, zero beyond) read as H rows of Lo, folded at their
    rows with weights e (DQ, H): -> (DQ, len(cols) Lo), [:, k Lo + c] = sum_h e[:, h] col_k[h Lo + c]."""
    D, H = e.shape
    n = len(cols)
    out = torch.empty((D, n * Lo), dtype=torch.int32, device=_dev())
    HCH = max(64, min(H, (1 << 22) // max(1, n * Lo)))
    nh = (H + HCH - 1) // HCH
    nct = (Lo + NT - 1) // NT
    for i, j_ in _host_batches(cols):
        cs = on_dev(cols[i:j_])
        for c in cs:
            assert c.dtype == torch.int32 and c.is_contiguous() and c.numel() <= H * Lo
        pt = kern.h2d(np.array([c.data_ptr() for c in cs], dtype=np.int64))
        ln = kern.h2d(np.array([c.numel() for c in cs], dtype=np.int64))
        pn = len(cs) * Lo
        part = torch.empty((nh, D, pn), dtype=torch.int32, device=_dev())
        kern.launch(_k(D)["cols_fold"], len(cs) * nh * nct, NT,
                    [ptr(pt), ptr(ln), i64(Lo), i64(H), ptr(e), i64(e.stride(0)), i64(HCH), ptr(part), i64(pn)])
        out[:, i * Lo:i * Lo + pn] = ((part.to(torch.int64) & 0xFFFFFFFF).sum(dim=0) % P).to(torch.int32)
    return out


def leaf_state(rows, state, chain):
    """rows (n <= 64, N) int32 codeword rows -> state (N/4, 8) (see module doc)."""
    n, N = rows.shape
    assert n <= CHUNK and rows.stride(1) == 1
    nl = N // 4
    if mhash.poseidon():
        from . import p2gpu
        p2gpu.leaf_chunk(rows, state, chain)
        return
    kern.launch(_k(DQ)["leaf_chunk"], _grid(nl), NT,
                [ptr(rows), i64(rows.stride(0)), i32(n), i64(nl), ptr(state), i32(chain)])


def leaf_digest_host(vals, h=None):
    """vals (ncols, 4) field values -> 32-byte leaf digest; h: digest of the leaf's earlier part
    (merged trees: the units before this one), chained like the chunks."""
    b = np.ascontiguousarray(np.asarray(vals) % P).astype("<u4")
    for i in range(0, b.shape[0], CHUNK):
        d = blake3.blake3(b[i:i + CHUNK].tobytes()).digest()
        h = d if h is None else blake3.blake3(h + d).digest()
    return h


def cap_level(nleaves):
    return max(0, nleaves.bit_length() - 1 - CAPLOG)


def _paths(levels, idx, depth):
    """Siblings of leaves idx (torch int64) up to `depth` levels -> (Q, depth, 8)."""
    out = []
    i = idx.clone()
    for lv in levels[:depth]:
        out.append(lv[i ^ 1])
        i = i >> 1
    if not out:
        return torch.zeros((idx.numel(), 0, 8), dtype=torch.int32, device=_dev())
    return torch.stack(out, dim=1)


def _check_mixed(dig, cm, mixed, path, i, cap):
    """Path of a mixed-height tree (GPCS._tree_levels): dig[c] the leaf digest of class c at this
    query; the classes in mixed below cm are hashed into the levels with 2^(c-1) nodes."""
    h = dig[cm]
    for L, sib in enumerate(path, 1):
        sb = sib.astype("<u4").tobytes()
        h = blake3.blake3(sb + h if i & 1 else h + sb).digest()
        i >>= 1
        if cm - L in mixed and cm - L != cm:
            h = blake3.blake3(h + dig[cm - L]).digest()
    return h == cap[i].astype("<u4").tobytes()


def _check_path(h, path, i, cap):
    for sib in path:
        sb = sib.astype("<u4").tobytes()
        h = blake3.blake3(sb + h if i & 1 else h + sb).digest()
        i >>= 1
    return h == cap[i].astype("<u4").tobytes()


def _itw2(G, n, level):
    """1 / (2 tw[level]) on the GPU for the 2^n domain."""
    key = (n, level)
    if key not in _ITW:
        tw = codec.get_twiddles(n)
        a = tw.dev[tw.offs[level]:tw.offs[level + 1]]
        two = ((a.to(torch.int64) * 2) % P).to(torch.int32)
        out = torch.empty_like(two)
        kern.launch(G.f["base_inv"], _grid(two.numel()), NT, [ptr(two), ptr(out), i64(two.numel())])
        _ITW[key] = out
    return _ITW[key]


_NONCANON = {}       # device: int32 flag, nonzero if a committed int32 column had a value outside [0, P)


def _note_noncanon(msg):
    """Set the device's flag if msg (contiguous int32, device) holds a value outside [0, P).  One kernel that reads
    msg once: torch comparisons over msg would cost about a quarter of its encoding (read at the PCS finish)."""
    dv = torch.cuda.current_device()
    if dv not in _NONCANON:
        _NONCANON[dv] = torch.zeros(1, dtype=torch.int32, device=msg.device)
    kern.launch(_k(DQ)["noncanon"], _grid(msg.numel()), NT, [ptr(msg), i64(msg.numel()), ptr(_NONCANON[dv])])


def noncanon_check():
    """Raise if a column encoded since the last check was not canonical (an int32 device column is used
    as field values as is; the kernels read negatives differently).  One read, at the PCS finish."""
    f = _NONCANON.pop(torch.cuda.current_device(), None)
    if f is not None and bool(f):
        raise ValueError("a committed int32 column holds values outside [0, P)")


def encode_cols(cols, c, pos=None, *, out=None):
    """Codewords of the columns; pos (device int64): only those symbols are needed (selective
    last pass, codec.encode_sel)."""
    n = 1 << c
    cols = on_dev(cols)
    if all(x.numel() == n and x.dtype == torch.int32 for x in cols):
        msg = torch.stack([x.reshape(n) for x in cols])
    else:
        msg = torch.zeros((len(cols), n), dtype=torch.int32, device=_dev())
        for k, x in enumerate(cols):
            msg[k, :x.numel()] = x
    _note_noncanon(msg)
    if pos is not None:
        return codec.encode_sel(msg, c + 1, pos)
    return codec.encode(msg, c + 1, 0, out=out)


def encoded_batches(cols, c, pos=None, span=None):
    """Yield the original CHUNK-wide hash inputs, optionally at selected symbols. A prover-known
    half-open span bounds the nonzero columns: RS(0) is zero at every symbol."""
    for i in range(0, len(cols), CHUNK):
        batch = cols[i:i + CHUNK]
        end = i + len(batch)
        if span is None or (span[0] <= i and end <= span[1]):
            cw = encode_cols(batch, c, pos)
            if pos is not None:
                cw = cw[:, pos].contiguous()
            yield cw
            del cw
            continue
        lo = min(end, max(i, span[0]))
        hi = max(i, min(end, span[1]))
        width = 2 << c if pos is None else pos.numel()
        rows = torch.empty((len(batch), width), device=_dev(), dtype=torch.int32)
        rows[:lo - i].zero_()
        rows[hi - i:].zero_()
        if lo < hi:
            dest = rows[lo - i:hi - i]
            if pos is None:
                encode_cols(cols[lo:hi], c, out=dest)
            else:
                dest.copy_(encode_cols(cols[lo:hi], c, pos)[:, pos])
            del dest
        yield rows
        del rows


def leaf_pass(cols, c, state=None, qleaf=None, span=None):
    """Encode one (unit, class) and hash its columns into the leaf states (state: the states of
    the leaves' earlier part, chained; None starts new leaves).  Returns (state, leaf values
    (Q, ncols, 4) or None)."""
    nl = 1 << (c - 1)
    chain = state is not None
    if state is None:
        state = torch.empty((nl, 8), dtype=torch.int32, device=_dev())
    vals = []
    if qleaf is not None:
        sym = (qleaf.view(-1, 1) * 4 + torch.arange(4, device=_dev()).view(1, -1)).reshape(-1)
    for i, cw in enumerate(encoded_batches(cols, c, span=span)):
        leaf_state(cw, state, 1 if (i or chain) else 0)
        if qleaf is not None:
            vals.append(cw[:, sym].reshape(cw.shape[0], -1, 4).permute(1, 0, 2))
        del cw
    return state, (torch.cat(vals, dim=1) if vals else None)


def tree_pass(cols, c, qleaf=None):
    """Encode + hash one (unit, class).  Returns (levels, leaf values (Q, ncols, 4) or None)."""
    state, vals = leaf_pass(cols, c, None, qleaf)
    return codec.merkle_levels(state), vals


def _emb(a):
    a = np.asarray(a, dtype=np.int64)
    if a.shape[0] == DO:
        return a
    out = np.zeros((DO,) + a.shape[1:], dtype=np.int64)
    out[:a.shape[0]] = a
    return out


class Unit:
    def __init__(self, name, items, cmax):
        self.name, self.items, self.cmax = name, list(items), cmax
        self.encode_span = None     # optional prover-only hint for a unit with a single tensor and class
        self.info = {}
        cls = {}
        for tn, K, c0 in self.items:
            self.info[tn] = (K, c0)
            c = self.tclass(tn)
            for b in range(K):
                for j in range(1 << max(0, c0 - cmax)):
                    cls.setdefault(c, []).append((tn, b, j))
        self.cls = dict(sorted(cls.items()))
        self.colidx = {c: {key: k for k, key in enumerate(v)} for c, v in self.cls.items()}

    def tclass(self, tn):
        return min(max(self.info[tn][1], CMIN), self.cmax)

    def columns(self, tensors, c):
        out = []
        for tn, b, j in self.cls[c]:
            K, c0 = self.info[tn]
            ln = 1 << min(c0, self.cmax)
            t = tensors[tn].reshape(-1)
            assert t.numel() == K << c0, (self.name, tn, t.numel(), K, c0)
            off = (b << c0) + j * ln
            out.append(t[off:off + ln])
        return out

    def col_claims(self, claims):
        """claims [(tname, pt (DQ, c0), {b: coef}, value)] -> class -> [(z (DQ, c), {k: coef}, value)]."""
        F = fe(DQ)
        out = {}
        for tn, pt, wb, v in claims:
            K, c0 = self.info[tn]
            c = self.tclass(tn)
            idx = self.colidx[c]
            assert pt.shape[1] == c0, (self.name, tn, pt.shape, c0)
            cd = {}
            if c0 > self.cmax:
                z, hi = pt[:, :self.cmax], pt[:, self.cmax:]
                for b, w in wb.items():
                    for j in range(1 << (c0 - self.cmax)):
                        e = F.c(w)
                        for t in range(hi.shape[1]):
                            x = F.c(hi[:, t])
                            e = F.mul(e, x if (j >> t) & 1 else F.sub(F.one, x))
                        cd[idx[(tn, b, j)]] = e
            else:
                z = pt if c == c0 else np.concatenate([pt, np.zeros((DQ, c - c0), dtype=np.int64)], axis=1)
                for b, w in wb.items():
                    cd[idx[(tn, b, 0)]] = F.c(w)
            out.setdefault(c, []).append((canon(z), cd, canon(v)))
        return out

    def col_claims_dev(self, claims, G):
        """col_claims for the prover: points stay lazy, coefficients on the device, no values.  The
        claims wider than cmax are expanded together: one eq table launch for all their high
        coordinates and one product of every coefficient with every eq(hi, j)."""
        from .lazy import lcat
        out, wide = {}, []
        for tn, pt, wb, _ in claims:
            K, c0 = self.info[tn]
            c = self.tclass(tn)
            idx = self.colidx[c]
            assert pt.shape[1] == c0, (self.name, tn, pt.shape, c0)
            cd = {}
            if c0 > self.cmax:
                z = pt[:, :self.cmax]
                wide.append((cd, tn, idx, list(wb), wb, pt[:, self.cmax:], c0 - self.cmax))
            else:
                z = pt if c == c0 else lcat([pt, np.zeros((DQ, c - c0), dtype=np.int64)])
                for b, w in wb.items():
                    cd[idx[(tn, b, 0)]] = w
            out.setdefault(c, []).append((z, cd, None))
        if wide:
            _expand_wide(G, wide)
        return out

def _hi_rows(hi):
    """A point's coordinates (lazy / numpy, (DQ, k)) as device rows (k, DQ)."""
    from .lazy import Lz
    if isinstance(hi, Lz):
        return hi.dev.T
    zz = np.asarray(hi, dtype=np.int64) % P
    return torch.from_numpy(zz.T.copy().astype(np.uint32).view(np.int32)).to(_dev())


def _expand_wide(G, wide):
    """col_claims_dev's wide claims [(cd, tn, idx, bs, wb, hi, k)]: cd[idx[(tn, b, j)]] = wb[b] eq(hi, j)."""
    from .sumcheck import eq_segments
    rows = torch.cat([_hi_rows(hi) for *_, hi, _ in wide]).contiguous()        # (sum k, DQ)
    segs, offs, st, off = [], [], 0, 0
    for *_, k in wide:
        segs.append((st, k))
        offs.append(off)
        st, off = st + k, off + (1 << k)
    eh = eq_segments(G, rows, segs, offs, off)                                 # (DQ, sum 2^k)
    W = _dev_rows(G, [wb[b] for _, _, _, bs, wb, _, _ in wide for b in bs]).T
    wi, ei, wo = [], [], 0
    for (_, _, _, bs, _, _, k), eo in zip(wide, offs):
        nj = 1 << k
        wi.append(np.repeat(np.arange(wo, wo + len(bs)), nj))
        ei.append(np.tile(np.arange(eo, eo + nj), len(bs)))
        wo += len(bs)
    wi = kern.h2d(np.concatenate(wi).astype(np.int64))
    ei = kern.h2d(np.concatenate(ei).astype(np.int64))
    E = G.mul(W.index_select(1, wi).contiguous(), eh.index_select(1, ei).contiguous())
    er = E.T.contiguous().unbind(0)
    q = 0
    for cd, tn, idx, bs, _, _, k in wide:
        for b in bs:
            for j in range(1 << k):
                cd[idx[(tn, b, j)]] = er[q]
                q += 1


def _by_point_dev(cl):
    """_by_point for the prover's device claims: points grouped by their draw keys (lazy.col_keys),
    so equal points group without being read; if a point has no keys every point is read once."""
    from .lazy import col_keys, materialize
    ks = [col_keys(z) for z, _, _ in cl]
    if any(k is None for k in ks):
        materialize([z for z, _, _ in cl])
        ks = [np.asarray(z, dtype=np.int64).tobytes() for z, _, _ in cl]
    out, pos = [], {}
    for (z, cd, v), key in zip(cl, ks):
        if key not in pos:
            pos[key] = len(out)
            out.append((z, []))
        out[pos[key]][1].append((cd, v))
    return out


def _dev_ef(G, x):
    """An ext value (numpy/F tuple/Lz/tensor (D,)) as a device int32 (D,)."""
    from .lazy import Lz
    if isinstance(x, Lz):
        return x.dev.reshape(-1)
    if torch.is_tensor(x):
        return x.reshape(-1)
    return G.to_dev(np.asarray(x, dtype=np.int64))


def _dev_rows(G, xs):
    """Ext values (numpy/F tuple/Lz/tensor) as device rows (n, D): the host values in one copy."""
    from .lazy import Lz
    dv = [i for i, x in enumerate(xs) if isinstance(x, Lz) or torch.is_tensor(x)]
    if len(dv) == len(xs):
        return torch.stack([_dev_ef(G, x) for x in xs])
    hv = [i for i in range(len(xs)) if not (isinstance(xs[i], Lz) or torch.is_tensor(xs[i]))]
    H = np.stack([np.asarray(xs[i], dtype=np.int64).reshape(-1) % P for i in hv]).astype(np.uint32).view(np.int32)
    if not dv:
        return kern.h2d(np.ascontiguousarray(H))
    out = torch.empty((len(xs), G.D), dtype=torch.int32, device=_dev())
    out[kern.h2d(np.array(hv, dtype=np.int64))] = kern.h2d(np.ascontiguousarray(H))
    out[kern.h2d(np.array(dv, dtype=np.int64))] = torch.stack([_dev_ef(G, xs[i]) for i in dv])
    return out


def _by_point(cl):
    out, pos = [], {}
    for z, cd, v in cl:
        key = z.tobytes()
        if key not in pos:
            pos[key] = len(out)
            out.append((z, []))
        out[pos[key]][1].append((cd, v))
    return out


def _combine(tr, F, cl):
    """Per-claim coefficients beta -> ({k: sum beta_i coef_ik}, sum beta_i v_i)."""
    beta = tr.challenge(len(cl))
    comb, claim = {}, F.zero
    for i, (cd, v) in enumerate(cl):
        bi = F.c(beta[:, i])
        claim = F.add(claim, F.mul(bi, F.c(v)))
        for k, cf in cd.items():
            comb[k] = F.add(comb.get(k, F.zero), F.mul(bi, F.c(cf)))
    return comb, claim


# a reduction kernel takes three tables per point: more points than this overflow the CUDA kernel
# parameter space (32 KiB), so larger sets are reduced in rounds
MAX_RED_POINTS = 64


def _max_points(c):
    """Points per reduction sumcheck: bounded by memory, by MAX_RED_POINTS and by the round kernel's
    argument struct (3 tables per point: eq's COL and ROW halves and g; sc.nslots int64 slots within
    CUDA's 32764-byte parameter limit; GLM units carry hundreds of claim points)."""
    kmax = (32764 // 8 - sc.nslots(0)) // (3 * (sc.nslots(1) - sc.nslots(0)))
    return max(2, min(kmax, MAX_RED_POINTS, RED_BYTES // (2 * (1 << c) * 4 * DQ)))


def _fv(G, cols, ks, e):
    cs = on_dev([cols[k] for k in ks])          # narrow or host columns as int32 device field values
    return G.dots([(c, e[:, :c.numel()]) for c in cs]).T


def _eqv(F, a, b):
    from . import vcore
    if vcore.ENABLED:
        return vcore.eqv(len(F.zero), a, b)
    e = F.one
    for j in range(a.shape[1]):
        e = F.mul(e, F.eq1(F.c(a[:, j]), F.c(b[:, j])))
    return e


class UC:
    """State of one (unit, class) after P2."""

    def __init__(self, unit, c, rho, alpha, y, v=None):
        self.unit, self.c, self.rho, self.alpha, self.y, self.v = unit, c, rho, alpha, y, v
        self.ncols = len(unit.cls[c])
        self.w = None
        self.g = None
        self.gfull = None          # prover, segment units: g on the device until the segment closes
        self.cap = None


class SEG:
    """A reduced segment: its units' claims (rho_t, y_t on g_t = sum_k alpha_tk f_tk) are brought
    to one point r by a sumcheck over NV variables, as in finish().  Per class c, H_c = sum_t lam_t
    eq(rho_t, r[NV-c:]) g_t, and the prover sends y_c = H_c(r[NV-c:]).  finish() treats every
    (segment, class) as one unit PU whose combined column is H_c (kept in host memory)."""

    def __init__(self, names, keys):
        self.names, self.keys = tuple(names), list(keys)
        self.pus = []              # one PU per class
        self.e1 = {}               # verifier: unit key -> lam_t eq(rho_t, r[NV-c:])


class PU:
    """(segment, class) as a unit of the global opening: point rho (DO, c), value y, folded v,
    combined column H in host memory (prover)."""

    def __init__(self, seg, c, rho, y, v=None):
        self.seg, self.c, self.rho, self.y, self.v = seg, c, rho, y, v
        self.unit = None
        self.alpha = None
        self.gh = None             # prover: pinned host copy of H_c
        self.hd = None             # prover: H_c on the device until it is copied
        self.w = None


class GPCS:
    def __init__(self, tr, prover, cmax=CMAX, queries=QUERIES, grind=GRIND):
        self.tr, self.prover = tr, prover
        self.cmax, self.queries, self.grind = cmax, queries, grind
        self.units = {}
        self.order = []
        self.caps = {}             # (unit, c) -> numpy (ncap, 8)
        self.capmsg = {}           # verifier, recorded: tree -> global index of the message that sent its cap
        self.ucs = {}              # (unit, c) -> UC
        self.stats = {}
        self._gbytes = 0
        # merged trees: units committed one after another (one layer's groups) share one Merkle
        # tree per class, whose leaf is the concatenation of their leaves (fewer paths per query)
        self.msets = []            # member unit names of each merge set, in commit order
        self.mset_of = {}          # unit name -> merge set id
        self._mstate = {}          # tree id -> leaf states while its members are committed
        # segments (one layer's units): reduced to one point per class when the last is opened
        self.seg_of = {}           # unit name -> segment index
        self.seg_decl = []         # member unit names of each segment
        self.segs = []             # SEG records of the reduced segments, in proof order
        self.seg_pending = []      # prover: (SEG, class) whose H still has to go to host memory
        self.kept = {}             # prover: tree id -> its levels in pinned host memory
        self.sent = set()          # sets (_sid) whose caps were sent: their units may be opened (GP1)
        self.final = False         # finish() started: no commitment or opening after it (GP2)

    def segment_decl(self, names):
        """Declare that units names (one layer's groups and weights) form a segment: once all are
        opened, segment() reduces their claims to one point per class (see SEG)."""
        i = len(self.seg_decl)
        self.seg_decl.append(tuple(names))
        for n in names:
            assert n in self.units and n not in self.seg_of
            self.seg_of[n] = i

    def merge(self, names):
        """Declare that units names (committed consecutively, in this order) share their trees."""
        sid = len(self.msets)
        self.msets.append(tuple(names))
        for n in names:
            assert n in self.units and n not in self.mset_of
            self.mset_of[n] = sid

    # Trees: the units of a set (a merge set, or a single unit) share one mixed-height tree: it is
    # built over the leaves of the set's largest class cm, and the leaf digests of a smaller class
    # c are hashed into the node level with 2^(c-1) nodes (node = H(H(left, right), leaf_c)), so a
    # query opens one path for every class.  Classes whose level would be above the cap (at most
    # 2^CAPLOG leaves: no path below their cap anyway) keep their own trees.
    def _sid(self, name):
        sid = self.mset_of.get(name)
        return ("u", name) if sid is None else sid

    def _members(self, sid):
        return (sid[1],) if isinstance(sid, tuple) else self.msets[sid]

    def _set_classes(self, sid):
        return sorted(set(c for n in self._members(sid) for c in self.units[n].cls))

    def _mixed(self, sid):
        """(cm, classes in the mixed tree) of a set."""
        cls = self._set_classes(sid)
        cm = cls[-1]
        lc = cap_level(1 << (cm - 1))
        return cm, [c for c in cls if cm - c <= lc]

    def _set_trees(self, sid):
        """Tree ids of a set, in the order their caps are sent: the mixed tree, then small ones."""
        cm, mixed = self._mixed(sid)
        return [("T", sid)] + [("S", sid, c) for c in self._set_classes(sid) if c not in mixed]

    def tree(self, name, c):
        sid = self._sid(name)
        return ("T", sid) if c in self._mixed(sid)[1] else ("S", sid, c)

    def set_last(self, keys):
        """Per (unit, class) key: True if it is the last key of its set in keys order."""
        last = {}
        for k in keys:
            last[self._sid(k[0])] = k
        return {k: last[self._sid(k[0])] == k for k in keys}

    def _tree_levels(self, tid, states):
        """Levels of tree tid from the leaf states {(sid, c): (2^(c-1), 8)} of its classes."""
        if tid[0] == "S":
            return codec.merkle_levels(states[(tid[1], tid[2])])
        sid = tid[1]
        cm, mixed = self._mixed(sid)
        cur = states[(sid, cm)]
        levels = [cur]
        L = 0
        while cur.shape[0] > 1:
            nxt = torch.empty((cur.shape[0] // 2, 8), dtype=torch.int32, device=cur.device)
            codec.node_hash(cur, nxt)
            L += 1
            if cm - L in mixed:
                inj = torch.stack([nxt, states[(sid, cm - L)]], dim=1).reshape(-1, 8).contiguous()
                nxt = torch.empty_like(nxt)
                codec.node_hash(inj, nxt)
            levels.append(nxt)
            cur = nxt
        return levels

    def _tree_c(self, tid):
        """The class whose leaf index addresses tree tid (its largest class)."""
        return self._mixed(tid[1])[0] if tid[0] == "T" else tid[2]

    # ------------------------------------------------------------ declare / P1
    def declare(self, name, items):
        self.units[name] = Unit(name, items, self.cmax)
        self.order.append(name)

    @property
    def NV(self):
        if getattr(self, "nv_fixed", None) is not None:      # a rank of a distributed prover (glmdist)
            return self.nv_fixed
        return max(c for u in self.units.values() for c in u.cls)

    def _not_final(self, what):
        if self.final:
            raise GPCSError(f"pcs: {what} after the global opening started (GP2: the class words and the claim are "
                            f"fixed when BaseFold starts)")

    def commit(self, name, tensors=None):
        self._not_final(f"commitment of {name}")
        u = self.units[name]
        tr = self.tr
        sid = self._sid(name)
        if sid in self.sent:
            raise GPCSError(f"pcs: second commitment of {name} (GP1: its caps were sent)")
        if self.prover:
            for c in u.cls:
                self._mstate[(sid, c)], _ = leaf_pass(u.columns(tensors, c), c, self._mstate.get((sid, c)),
                                                       span=u.encode_span)
        if name != self._members(sid)[-1]:
            return
        self.sent.add(sid)
        for tid in self._set_trees(sid):
            if self.prover:
                levels = self._tree_levels(tid, self._mstate)
                self._send_cap(levels, self._tree_c(tid), tid)
                if KEEP_TREES:
                    self._keep_levels(tid, levels)
                del levels
            else:
                b = tr.send_bytes(None)
                self.caps[tid] = np.frombuffer(b, dtype="<u4").reshape(-1, 8).astype(np.uint32)
                self.capmsg[tid] = tr.pos - 1
                reg = getattr(tr, "cap_sent", None)
                if reg is not None:          # recording: pins and path checks find this cap's message by index
                    g = reg(self.caps[tid], tr.pos - 1)
                    if g is not None:        # the GLM recorder (zk.recur_glm) returns the global index (forks)
                        self.capmsg[tid] = g
        if self.prover:
            for c in self._set_classes(sid):
                self._mstate.pop((sid, c), None)

    def _keep_levels(self, tid, levels):
        """Copy a tree's levels k0..cap (k0 = min(KEEP_DROP, cap level)) to the pinned pool (side
        stream); skipped if the budget is out."""
        _POOL.begin()
        lc = cap_level(1 << (self._tree_c(tid) - 1))
        k0 = min(KEEP_DROP, lc)
        levels = levels[k0:lc + 1]
        hs = []
        for lv in levels:
            h = _POOL.get(tuple(lv.shape))
            if h is None:
                return
            hs.append(h)
        ev = torch.cuda.Event()
        ev.record()
        with torch.cuda.stream(_POOL.stream):
            _POOL.stream.wait_event(ev)
            for h, lv in zip(hs, levels):
                h.copy_(lv, non_blocking=True)
                lv.record_stream(_POOL.stream)
        self.kept[tid] = (k0, hs)

    def _sub_leaves(self, tid, c, qs, NV):
        """Leaves of class c that the query pass hashes for tree tid: with k0 dropped levels and c
        injected at level L = tc - c <= k0, the 2^(k0 - L) leaves under each queried level-k0 node
        (block-major, blocks sorted); else the queried leaves.  Returns (leaf indices, position of
        each query's leaf among them), numpy int64."""
        tc = self._tree_c(tid)
        k0 = self.kept[tid][0]
        ti = qs >> (NV - tc)
        L = tc - c
        if L > k0:
            return ti >> L, np.arange(len(qs))
        kc = k0 - L
        B = np.unique(ti >> k0)
        need = ((B[:, None] << kc) + np.arange(1 << kc)[None, :]).reshape(-1)
        pos = np.searchsorted(B, ti >> k0) * (1 << kc) + ((ti >> L) & ((1 << kc) - 1))
        return need, pos

    def _kept_paths(self, tid, sstate, qs, NV):
        """(cap, paths (Q, cap level, 8)) of kept tree tid: levels below k0 rebuilt from the
        subtree leaf states sstate {(sid, c)} (_sub_leaves layout), the rest from the kept levels."""
        sid, tc = tid[1], self._tree_c(tid)
        mixed = self._mixed(sid)[1] if tid[0] == "T" else []
        k0, hs = self.kept[tid]
        lc = cap_level(1 << (tc - 1))
        ti = qs >> (NV - tc)
        B = np.unique(ti >> k0)
        bpos = np.searchsorted(B, ti >> k0)
        cur = sstate[(sid, tc)]
        sub = [cur]
        for L in range(1, k0 + 1):
            nxt = torch.empty((cur.shape[0] // 2, 8), dtype=torch.int32, device=cur.device)
            codec.node_hash(cur, nxt)
            if tc - L in mixed:
                inj = torch.stack([nxt, sstate[(sid, tc - L)]], dim=1).reshape(-1, 8).contiguous()
                nxt = torch.empty_like(nxt)
                codec.node_hash(inj, nxt)
            sub.append(nxt)
            cur = nxt
        assert torch.equal(sub[k0].cpu(), hs[0][torch.from_numpy(B)]), f"{tid}: rebuilt subtree differs"
        out = []
        for l in range(lc):
            sib = (ti >> l) ^ 1
            if l < k0:
                m = (1 << (k0 - l)) - 1
                out.append(sub[l][torch.from_numpy(bpos * (m + 1) + (sib & m)).to(cur.device)].cpu())
            else:
                out.append(hs[l - k0][torch.from_numpy(sib)])
        pth = torch.stack(out, dim=1) if out else torch.zeros((len(qs), 0, 8), dtype=torch.int32)
        return hs[lc - k0].clone(), pth

    def _send_cap(self, levels, c, key):
        """Prover: send a tree's cap (asynchronous download, absorbed in order later)."""
        cap = levels[cap_level(1 << (c - 1))]
        hb = torch.empty(cap.shape, dtype=cap.dtype, pin_memory=True)
        hb.copy_(cap, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        del levels

        def sent(hb=hb, ev=ev, key=key):
            # asynchronous cap download: absorbed (in order) when the transcript is next used
            ev.synchronize()
            b = hb.numpy().astype("<i4").tobytes()
            self.caps[key] = np.frombuffer(b, dtype="<u4").reshape(-1, 8).astype(np.uint32)
            return b
        self.tr.send_bytes_deferred(sent)

    def cap_bytes(self, name):
        """The caps commit sent after unit name, in order: its set's caps when it is the set's last
        member (an unmerged unit is its own set), else none."""
        self.tr.flush()
        sid = self._sid(name)
        if name != self._members(sid)[-1]:
            return []
        return [self.caps[tid].astype("<u4").tobytes() for tid in self._set_trees(sid)]

    def cap_msgs(self, name, merged=False):
        """Verifier: the indices of the messages that sent the caps of unit name, in commit order (pins by index:
        equal cap bytes in two messages would make a lookup by value ambiguous).  merged: those of
        its whole set (the Qwen pipeline's callers); else (the GLM pipeline) none unless name is its set's last member
        (the one that sent them; for an unmerged unit, its own caps)."""
        sid = self._sid(name)
        if not merged and name != self._members(sid)[-1]:
            return []
        return [self.capmsg[tid] for tid in self._set_trees(sid)]

    def set_cap_msgs(self, name):
        """Recorded verifier: the global message indices of set_cap_bytes(name)'s caps, in the same order."""
        return [self.capmsg[tid] for tid in self._set_trees(self._sid(name))]

    def set_cap_bytes(self, name):
        """The caps of the set (merged or single unit) of unit name, in commit order."""
        self.tr.flush()
        return [self.caps[tid].astype("<u4").tobytes() for tid in self._set_trees(self._sid(name))]

    def commit_caps(self, name, caps):
        """Prover: commit unit name whose caps are known (cap_bytes: the precomputed weight commitment
        C_W, or a distributed prover's units).  The trees are rebuilt from the tensors when the unit
        is queried, as for every unit."""
        assert self.prover
        self._not_final(f"commitment of {name}")
        sid = self._sid(name)
        if name != self._members(sid)[-1]:
            assert not caps
            return
        if sid in self.sent:
            raise GPCSError(f"pcs: second commitment of {name} (GP1: its caps were sent)")
        tids = self._set_trees(sid)
        if not (len(caps) == len(tids)):
            raise ValueError("proof: message shape")
        self.sent.add(sid)
        for tid, b in zip(tids, caps):
            self.tr.send_bytes(b)
            self.caps[tid] = np.frombuffer(b, dtype="<u4").reshape(-1, 8).astype(np.uint32)

    # ------------------------------------------------------------ P2
    def _openable(self, name):
        """(GP1) A unit is opened once, after its set's caps were sent (so its coefficients alpha are drawn after
        its columns are committed), and before finish()."""
        self._not_final(f"opening of {name}")
        if name not in self.units:
            raise GPCSError(f"pcs: opening of undeclared unit {name}")
        if self._sid(name) not in self.sent:
            raise GPCSError(f"pcs: opening of {name} before its commitment was sent (GP1)")
        if any((name, c) in self.ucs for c in self.units[name].cls):
            raise GPCSError(f"pcs: second opening of {name} (GP1)")

    def open(self, name, claims, tensors=None):
        """claims [(tname, pt (DQ, c0), {b: coef}, value)]: sum_b coef_b f~_{tname,b}(pt) = value."""
        self._openable(name)
        if self.prover:                 # the prover opens on the device transcript; this path is the verifier's
            return self._open_dev(name, claims, tensors)
        u = self.units[name]
        tr = self.tr
        F4, F8 = fe(DQ), fe(DO)
        G4, G8 = gops(DQ), gops(DO)
        E4 = G4.E
        bycls = u.col_claims(claims)
        NV = self.NV
        tr.absorb(b"pcs-open|" + label_name(name))
        for c, cnames in u.cls.items():
            ncols = len(cnames)
            cols = u.columns(tensors, c) if self.prover else None
            pc = _by_point(bycls.get(c, []))
            mp = _max_points(c)
            while len(pc) > mp:
                new = []
                for i in range(0, len(pc), mp):
                    batch = pc[i:i + mp]
                    r, chk = self._reduce(tr, G4, F4, E4, cols, c, batch)
                    ks = sorted(set(k for _, cl in batch for cd, _ in cl for k in cd))
                    if self.prover:
                        e = G4.eq_table(r)
                        fk = tr.send(_fv(G4, cols, ks, e).T).T
                        del e
                    else:
                        fk = tr.send(None).T
                        if not (fk.shape == (DQ, len(ks))):
                            raise ValueError("proof: message shape")
                    if not self.prover and not chk({k: fk[:, j] for j, k in enumerate(ks)}):
                        raise ValueError(f"pcs {name}: point reduction failed")
                    new.append((r, [({k: F4.one}, fk[:, j]) for j, k in enumerate(ks)]))
                pc = new
            if pc:
                rho, chk = self._reduce(tr, G4, F4, E4, cols, c, pc)
            else:
                rho, chk = tr.challenge(c), None
            if self.prover:
                e = G4.eq_table(rho)
                fv = tr.send(_fv(G4, cols, range(ncols), e).T).T
                del e
            else:
                fv = tr.send(None).T
                if not (fv.shape == (DQ, ncols)):
                    raise ValueError("proof: message shape")
            if not self.prover and chk is not None and not chk({k: fv[:, k] for k in range(ncols)}):
                raise ValueError(f"pcs {name}: point reduction failed")
            alpha = tr.challenge(ncols, D=DO)
            y = F8.zero
            for k in range(ncols):
                y = F8.add(y, F8.mul(F8.c(alpha[:, k]), F8.c(_emb(fv[:, k]))))
            uc = UC(u, c, rho, alpha, y)
            if self.prover:
                m = max(0, c - (NV - min(NLOW, NV)))
                g = G8.zeros(1 << c)
                lincomb(g, cols, alpha)
                re = _emb(rho)
                for j in range(c - 1, m - 1, -1):
                    g = G8.fold_hi(g, re[:, j])
                uc.v = g
                del cols
            self.ucs[(name, c)] = uc

    def _open_dev(self, name, claims, tensors):
        """The prover's open with every challenge, point and value on the device: one device
        transcript segment per open (none in a device session); the transcript bytes and
        messages are those of open().  rho, alpha and y stay lazy until finish."""
        from . import devtr as _dv
        from .lazy import Lz
        u = self.units[name]
        tr = self.tr
        F4 = fe(DQ)
        G4, G8 = gops(DQ), gops(DO)
        with _nv("o.claims"):
            bycls = u.col_claims_dev(claims, G4)
        NV = self.NV
        tr.absorb(b"pcs-open|" + label_name(name))
        dt = _dv.get(tr)
        for c, cnames in u.cls.items():
            ncols = len(cnames)
            with _nv("o.stage"):
                cols, staged = _stage(u.columns(tensors, c))
                pc = [(z, [cd for cd, _ in cl]) for z, cl in _by_point_dev(bycls.get(c, []))]
            mp = _max_points(c)
            while len(pc) > mp:
                new = []
                for i in range(0, len(pc), mp):
                    batch = pc[i:i + mp]
                    r = self._reduce_dev(dt, G4, F4, cols, c, batch)
                    ks = sorted(set(k for _, cds in batch for cd in cds for k in cd))
                    with _nv("o.dots"):
                        e = G4.eq_table(r)
                        dt.send(G4.dots_dev([(x, e[:, :x.numel()]) for x in on_dev([cols[k] for k in ks])]))
                    del e
                    new.append((r, [{k: F4.one} for k in ks]))
                pc = new
            if pc:
                rho = self._reduce_dev(dt, G4, F4, cols, c, pc)
            else:
                rho = Lz(dt.challenge(c).T)
            # one pass over the columns: fold the high variables at rho (small eq table), then the
            # column values f_k(rho) and the folded combination v = sum_k alpha_k f_k(., rho_hi)
            nvf = _nv("o.fold"); nvf.__enter__()
            m = max(0, c - (NV - min(NLOW, NV)))
            rr = rho.dev.T.contiguous() if c else torch.zeros((0, DQ), dtype=torch.int32, device=_dev())
            fo = fold_cols(cols, _eq_rows(G4, rr[m:]), 1 << m)                             # (DQ, ncols 2^m)
            e_lo = _eq_rows(G4, rr[:m])
            fv = G4.mul(fo, e_lo.repeat(1, ncols).contiguous()).to(torch.int64).view(DQ, ncols, 1 << m)
            fv = (fv.sum(dim=2) % P).to(torch.int32).T.contiguous()                         # (ncols, DQ)
            dt.send(fv)
            alpha = dt.challenge(ncols, D=DO)                                                # (ncols, DO)
            fv8 = torch.zeros((DO, ncols), dtype=torch.int32, device=_dev())
            fv8[:DQ] = fv.T
            yv = (G8.mul(alpha.T.contiguous(), fv8).to(torch.int64).sum(dim=1) % P).to(torch.int32)
            uc = UC(u, c, rho, Lz(alpha.T), Lz(yv))
            nvf.__exit__(); nvf = _nv("o.g"); nvf.__enter__()
            fo8 = torch.zeros((DO, ncols << m), dtype=torch.int32, device=_dev())
            fo8[:DQ] = fo
            del fo
            g = G8.mul(alpha.T.contiguous().repeat_interleave(1 << m, dim=1), fo8).to(torch.int64)
            g = (g.view(DO, ncols, 1 << m).sum(dim=1) % P).to(torch.int32)
            del fo8
            re = rr
            uc.v = g
            uc._keep = re
            if name in self.seg_of:               # the segment's reduction needs g in full
                nvf.__exit__(); nvf = _nv("o.gfull"); nvf.__enter__()
                uc.gfull = G8.zeros(1 << c)
                lincomb(uc.gfull, cols, alpha.T.contiguous())
            nvf.__exit__()
            del cols
            self.ucs[(name, c)] = uc
            # the staged columns' memory back to the driver (CuPy kernels allocate there) when the device runs
            # short: releasing torch's cache is a sync and a reallocation at the next class
            if staged and torch.cuda.mem_get_info()[0] < EMPTY_BELOW:
                torch.cuda.empty_cache()
        dt.finish()

    def _reduce_dev(self, dt, G4, F4, cols, c, groups):
        """_reduce on the device transcript dt (prover): groups [(z, [coef dict])] -> rho Lz (DQ, c).
        The groups' betas are drawn first (in order; nothing else touches the transcript here),
        then their coefficient rows, accumulators and eq tables are built a launch each for all."""
        from .lazy import Lz
        from .sumcheck import eq_segments
        nvr = _nv("o.red"); nvr.__enter__()
        betas = [dt.challenge(len(cds)) for _, cds in groups]                               # (n, DQ) each
        kss = [sorted(set(k for cd in cds for k in cd)) for _, cds in groups]
        pos, rows, cst = [], [], [0]
        for (_, cds), ks in zip(groups, kss):
            kp = {k: j for j, k in enumerate(ks)}
            for i, cd in enumerate(cds):
                for k, cf in cd.items():
                    pos.append(cst[-1] + i * len(ks) + kp[k])
                    rows.append(cf)
            cst.append(cst[-1] + len(cds) * len(ks))
        C = torch.zeros((cst[-1], DQ), dtype=torch.int32, device=_dev())
        C[kern.h2d(np.array(pos, dtype=np.int64))] = _dev_rows(G4, rows)
        gs = torch.zeros((len(groups), DQ, 1 << c), dtype=torch.int32, device=_dev())
        h = c // 2
        if 0 < h and c - h <= 14:
            zr = torch.cat([_hi_rows(z) for z, _ in groups]).contiguous()                  # (G c, DQ)
            nl, nh = 1 << h, 1 << (c - h)
            segs = [s for i in range(len(groups)) for s in ((i * c, h), (i * c + h, c - h))]
            offs = [o for i in range(len(groups)) for o in (i * (nl + nh), i * (nl + nh) + nl)]
            eqb = eq_segments(G4, zr, segs, offs, len(groups) * (nl + nh))
            eqs = [[Tab(eqb[:, o:o + nl], COL, h, shared=True), Tab(eqb[:, o + nl:o + nl + nh], ROW, h, shared=True)]
                   for o in offs[::2]]
        else:
            eqs = [_eq_split(G4, z, c) for z, _ in groups]
        tabs, terms = [], []
        for i, ks in enumerate(kss):
            comb = G4.comb_coefs(betas[i], C[cst[i]:cst[i + 1]])
            lincomb(gs[i], [cols[k] for k in ks], comb)
            tabs += eqs[i] + [Tab(gs[i], FULL)]
            terms.append((np.array(F4.one), [len(tabs) - 3, len(tabs) - 2, len(tabs) - 1]))
        nvr.__exit__()
        rho, _, _ = sc.prove(dt, DQ, c, tabs, terms, np.zeros(DQ, dtype=np.int64), label=b"pcs-red", dev=True)
        del tabs, gs
        return Lz(rho.T.contiguous())

    # ------------------------------------------------------------ segments
    def segment(self, i):
        """Close segment i (all its units opened): the sumcheck of finish() over its units alone
        brings their claims to one point r; the prover keeps H_c on the device (seg_pending: the
        caller copies it to host memory, see flush_segments) and sends y_c = H_c(r[NV-c:])."""
        self._not_final(f"segment {i}")
        names = self.seg_decl[i]
        if any(sg.names == tuple(names) for sg in self.segs):
            raise GPCSError(f"pcs: segment {i} closed twice (GP1)")
        keys = [(n, c) for n in names for c in self.units[n].cls]
        if not all(k in self.ucs for k in keys):
            raise GPCSError(f"pcs: segment {i}: units not opened (GP1)")
        seg = SEG(names, keys)
        self.tr.absorb(b"pcs-seg")
        if self.prover:
            self._segment_dev(seg)
        else:
            self._segment_ver(seg)
        self.segs.append(seg)
        return seg

    def _segment_dev(self, seg):
        from . import devtr as _dv
        from .lazy import Lz
        G8 = gops(DO)
        NV = self.NV
        NL = min(NLOW, NV)
        dt = _dv.get(self.tr)
        ucs = [self.ucs[k] for k in seg.keys]
        lam = dt.challenge(len(ucs), D=DO)                                    # (n, DO)
        classes = sorted(set(uc.c for uc in ucs))
        idx = {c: [t for t, uc in enumerate(ucs) if uc.c == c] for c in classes}
        mc = {c: max(0, c - (NV - NL)) for c in classes}

        def rows8(pt, a, b):                     # coordinates a..b-1 of a point (D, k) as rows (b-a, DO)
            d = pt.dev if isinstance(pt, Lz) else pt
            out = torch.zeros((b - a, DO), dtype=torch.int32, device=_dev())
            out[:, :d.shape[0]] = d[:, a:b].T
            return out
        st = {}
        for c in classes:
            Y = torch.stack([ucs[t].y.dev for t in idx[c]], dim=1)            # (DO, n_c)
            L = torch.stack([lam[t] for t in idx[c]], dim=1)                       # (DO, n_c)
            C = (G8.mul(L, Y).to(torch.int64).sum(dim=1, keepdim=True) * pow(2, NV - c, P) % P).to(torch.int32)
            E = V = None
            if mc[c] > 0:
                E = torch.cat([G8.scale_p(_eq_rows(G8, rows8(ucs[t].rho, 0, mc[c])), lam[t]) for t in idx[c]], dim=1)
                V = torch.cat([ucs[t].v for t in idx[c]], dim=1)
            st[c] = {"C": C, "E": E, "V": V}
        r = []
        self._rounds_dev(dt, G8, st, classes, NV, 0, NL, r)
        for c in classes:                        # P3 on the kept g_t: w_t = g_t(r_lo, .)
            m = mc[c]
            ws = []
            for t in idx[c]:
                g = ucs[t].gfull
                for j in range(m):
                    g = G8.fold_p(g, r[NV - c + j].data_ptr())
                ws.append(g)
            coefs = [st[c]["E"][:, k:k + 1] for k in range(len(idx[c]))] if m > 0 else [lam[t] for t in idx[c]]
            if c - m > 0:
                st[c]["E"] = torch.cat([G8.scale_p(_eq_rows(G8, rows8(ucs[t].rho, m, c)), cf.reshape(-1))
                                        for t, cf in zip(idx[c], coefs)], dim=1)
                st[c]["V"] = torch.cat(ws, dim=1)
            del ws
        self._rounds_dev(dt, G8, st, classes, NV, NL, NV, r)
        ys = []
        for c in classes:
            E, V = st[c]["E"], st[c]["V"]                                    # (DO, n_c): coefficients, g_t(r)
            ys.append((G8.mul(E, V).to(torch.int64).sum(dim=1) % P).to(torch.int32))
            H = G8.zeros(1 << c)
            for k, t in enumerate(idx[c]):
                H = G8.add(H, G8.scale_p(ucs[t].gfull, E[:, k].contiguous()))
                ucs[t].gfull = None
            m = mc[c]
            v = H
            for j in range(c - 1, m - 1, -1):
                v = G8.fold_hi_p(v, r[NV - c + j].data_ptr())
            pt = torch.stack(r[NV - c:], dim=0).T.contiguous()                # (DO, c)
            pu = PU(seg, c, Lz(pt), Lz(ys[-1]), v)
            pu.hd = H
            seg.pus.append(pu)
        Ysend = torch.stack(ys, dim=0)                                       # (n classes, DO)
        dt.send(Ysend)
        seg._keep = (lam, r, Ysend)
        dt.finish()
        self.seg_pending.extend(seg.pus)
        if not torch.cuda.is_current_stream_capturing():
            self.flush_segments()

    def flush_segments(self):
        """Prover: copy the pending segments' H_c to pinned host memory (side stream; the device
        tensors are released once the copies have run)."""
        if not self.seg_pending:
            return
        _POOL.begin()
        ev = torch.cuda.Event()
        ev.record()
        with torch.cuda.stream(_POOL.stream):
            _POOL.stream.wait_event(ev)
            for pu in self.seg_pending:
                gh = _POOL.get(tuple(pu.hd.shape), force=True)
                gh.copy_(pu.hd, non_blocking=True)
                pu.hd.record_stream(_POOL.stream)
                pu.gh, pu.hd = gh, None
        self.seg_pending = []

    def _rounds_dev(self, dt, G8, st, classes, NV, j0, j1, r):
        """_rounds for the prover on a device transcript: no host values."""
        inv2 = (P + 1) // 2
        for j in range(j0, j1):
            pairs, consts = [], []
            for c in classes:
                s = st[c]
                if j < NV - c:
                    consts.append(s["C"])
                else:
                    E, V = s["E"], s["V"]
                    E0, E1 = E[:, 0::2].contiguous(), E[:, 1::2].contiguous()
                    V0, V1 = V[:, 0::2].contiguous(), V[:, 1::2].contiguous()
                    E2 = ((2 * E1.to(torch.int64) - E0.to(torch.int64)) % P).to(torch.int32)
                    V2 = ((2 * V1.to(torch.int64) - V0.to(torch.int64)) % P).to(torch.int32)
                    pairs += [(E0, V0), (E1, V1), (E2, V2)]
            ev = torch.zeros((3, DO), dtype=torch.int64, device=_dev())
            if pairs:
                ds = G8.dots_dev(pairs).to(torch.int64)                       # (3 n, DO)
                ev += ds.view(-1, 3, DO).sum(dim=0)
            if consts:
                h = torch.cat(consts, dim=1).to(torch.int64).sum(dim=1) % P * inv2 % P
                ev += h.view(1, DO)
            dt.send((ev % P).to(torch.int32))
            x = dt.challenge(D=DO)
            r.append(x)
            for c in classes:
                s = st[c]
                if j < NV - c:
                    s["C"] = (s["C"].to(torch.int64) * inv2 % P).to(torch.int32)
                else:
                    s["E"] = G8.fold_p(s["E"], x.data_ptr())
                    s["V"] = G8.fold_p(s["V"], x.data_ptr())

    def _segment_ver(self, seg):
        F8 = fe(DO)
        NV = self.NV
        tr = self.tr
        ucs = [self.ucs[k] for k in seg.keys]
        lam = tr.challenge(len(ucs), D=DO)
        classes = sorted(set(uc.c for uc in ucs))
        claim = F8.zero
        for t, uc in enumerate(ucs):
            claim = F8.add(claim, F8.smul(F8.mul(F8.c(lam[:, t]), F8.c(uc.y)), pow(2, NV - uc.c, P)))
        r = []
        claim = self._rounds(tr, F8, None, {}, classes, NV, 0, NV, claim, r)
        Y = tr.send(None)
        if not (Y.shape == (len(classes), DO)):
            raise ValueError("proof: message shape")
        tot = F8.zero
        for i in range(len(classes)):
            tot = F8.add(tot, F8.c(Y[i]))
        if tot != claim:
            raise ValueError("pcs: segment reduction failed")
        rr = np.stack([np.array(x) for x in r], axis=1)
        for t, (k, uc) in enumerate(zip(seg.keys, ucs)):
            seg.e1[k] = F8.mul(F8.c(lam[:, t]), _eqv(F8, _emb(uc.rho), rr[:, NV - uc.c:]))
        for i, c in enumerate(classes):
            seg.pus.append(PU(seg, c, rr[:, NV - c:], F8.c(Y[i])))

    def _prov(self, provider, skip=None):
        if provider is None:
            return
        try:
            it = provider(skip) if skip else provider()
        except TypeError:
            it = provider()
        yield from it

    def _reduce(self, tr, G4, F4, E4, cols, c, groups):
        """One sumcheck sum_z eq(z, x) g_z(x).  Returns (rho, check(fv: k -> value) -> bool)."""
        combs, claim = [], F4.zero
        tabs, terms = [], []
        for z, cl in groups:
            comb, cz = _combine(tr, F4, cl)
            claim = F4.add(claim, cz)
            combs.append((z, comb))
            if self.prover:
                ks = sorted(comb)
                g = G4.zeros(1 << c)
                lincomb(g, [cols[k] for k in ks], np.array([comb[k] for k in ks], dtype=np.int64).T)
                tabs += _eq_split(G4, z, c) + [Tab(g, FULL)]
                terms.append((np.array(F4.one), [len(tabs) - 3, len(tabs) - 2, len(tabs) - 1]))
        if self.prover:
            rho, _, red = sc.prove(tr, DQ, c, tabs, terms, np.array(claim), label=b"pcs-red")
            del tabs
        else:
            rho, red = sc.verify(tr, E4, c, 2, np.array(claim), label=b"pcs-red")

        def check(fv):
            exp = F4.zero
            for z, comb in combs:
                s_ = F4.zero
                for k, cf in comb.items():
                    s_ = F4.add(s_, F4.mul(cf, F4.c(fv[k])))
                exp = F4.add(exp, F4.mul(_eqv(F4, z, rho), s_))
            return exp == F4.c(red)
        return rho, check

    # ------------------------------------------------------------ finish
    def finish(self, provider=None):
        """provider(skip): iterator of (unit name, tensors) over every unit not in skip (prover).
        The global opening runs over the units outside segments and one unit PU per (segment,
        class); only the units outside segments are read in P3 and P4, the PUs' combined columns
        come from host memory, and P5 reads every unit."""
        if self.prover:
            noncanon_check()
        tr = self.tr
        keys = [(n, c) for n in self.order for c in self.units[n].cls]
        # (GP1) every unit opened and every segment closed before the weights are drawn; (GP2) no commitment or
        # opening after this point; (GP2, GP4) the classes' layout: checked before any message
        self._not_final("a second global opening")
        if not all(k in self.ucs for k in keys) or set(self.ucs) != set(keys):
            raise GPCSError("pcs: every unit must be opened, once (GP1)")
        if len(self.segs) != len(self.seg_decl):
            raise GPCSError("pcs: every segment must be closed (GP1)")
        NV, _ = check_layout([c for _, c in keys])
        if NV != self.NV:
            raise GPCSError("pcs: NV")
        self.final = True
        F8 = fe(DO)
        G8 = gops(DO)
        NL = min(NLOW, NV)
        gkeys = [k for k in keys if k[0] not in self.seg_of]
        pus = [pu for seg in self.segs for pu in seg.pus]
        if self.prover:                  # lazy values of _open_dev and the segments, one transfer
            from .lazy import materialize, is_lazy
            self.flush_segments()
            ucs_ = [self.ucs[k] for k in gkeys]
            materialize([[uc.rho, uc.alpha, uc.y] for uc in ucs_] + [[pu.rho, pu.y] for pu in pus])
            for uc in ucs_ + pus:
                for a in ("rho", "alpha", "y"):
                    v = getattr(uc, a)
                    if is_lazy(v):
                        setattr(uc, a, F8.c(v.np()) if a == "y" else v.np())
                uc._keep = None
            for k in keys:
                if k[0] in self.seg_of:
                    self.ucs[k]._keep = None
                    self.ucs[k].v = None
        tr.absorb(b"pcs-finish")
        ucs = [self.ucs[k] for k in gkeys] + pus
        if len(set(map(id, ucs))) != len(ucs):          # (GP1) one independent weight kappa_t per opened class
            raise GPCSError("pcs: an opened class is weighted twice (GP1)")
        lam = tr.challenge(len(ucs), D=DO)
        for t, uc in enumerate(ucs):
            uc.lam = F8.c(lam[:, t])
        classes = sorted(set(uc.c for uc in ucs))
        byc = {c: [uc for uc in ucs if uc.c == c] for c in classes}
        mc = {c: max(0, c - (NV - NL)) for c in classes}
        claim = F8.zero
        for uc in ucs:
            claim = F8.add(claim, F8.smul(F8.mul(uc.lam, uc.y), pow(2, NV - uc.c, P)))
        # class state: constant part C_c (inactive) or tables (E, V)
        st = {}
        for c in classes:
            C = F8.zero
            for uc in byc[c]:
                C = F8.add(C, F8.smul(F8.mul(uc.lam, uc.y), pow(2, NV - c, P)))
            st[c] = {"C": C, "E": None, "V": None}
        if self.prover:
            for c in classes:
                if mc[c] > 0:
                    st[c]["E"] = torch.cat([G8.scale(G8.eq_table(_emb(uc.rho[:, :mc[c]])), np.array(uc.lam))
                                            for uc in byc[c]], dim=1)
                    st[c]["V"] = torch.cat([uc.v for uc in byc[c]], dim=1)
                    for uc in byc[c]:
                        uc.v = None
        r = []
        tlog = os.environ.get("ZK_PCSLOG") and self.prover
        t0 = time.time()

        def tick(what):
            nonlocal t0
            if tlog:
                torch.cuda.synchronize()
                print(f"[pcs] {what}: {time.time() - t0:.2f}s", flush=True)
                t0 = time.time()
        claim = self._rounds(tr, F8, G8, st, classes, NV, 0, NL, claim, r)
        tick("rounds lo")
        if self.prover:
            self.p3_pass(provider, r, mc, NV, pus)
            for c in classes:
                m = mc[c]
                if m > 0:
                    Ef = G8.to_host(st[c]["E"])          # (8, n_t): lambda eq(rho_lo, r_lo)
                    coefs = [Ef[:, i] for i in range(len(byc[c]))]
                else:
                    coefs = [np.array(uc.lam) for uc in byc[c]]
                if c - m > 0:
                    st[c]["E"] = torch.cat([G8.scale(G8.eq_table(_emb(uc.rho[:, m:])), cf)
                                            for uc, cf in zip(byc[c], coefs)], dim=1)
                    st[c]["V"] = torch.cat([uc.w for uc in byc[c]], dim=1)
                for uc in byc[c]:
                    uc.w = None
        tick("P3 pass")
        claim = self._rounds(tr, F8, G8, st, classes, NV, NL, NV, claim, r)
        tick("rounds hi")
        V = claim
        rr = np.stack([np.array(x) for x in r], axis=1) if r else np.zeros((DO, 0), dtype=np.int64)
        for uc in ucs:
            uc.sc = F8.mul(uc.lam, _eqv(F8, _emb(uc.rho), rr[:, NV - uc.c:]))
        if not self.prover:              # column coefficients for the query checks
            for k in gkeys:
                uc = self.ucs[k]
                uc.coef = np.stack([np.array(F8.mul(uc.sc, F8.c(uc.alpha[:, j]))) for j in range(uc.ncols)], axis=1)
            for seg in self.segs:
                scc = {pu.c: pu.sc for pu in seg.pus}
                for k in seg.keys:
                    uc = self.ucs[k]
                    s2 = F8.mul(scc[uc.c], seg.e1[k])
                    uc.coef = np.stack([np.array(F8.mul(s2, F8.c(uc.alpha[:, j]))) for j in range(uc.ncols)], axis=1)
        H = None
        if self.prover:
            H = self.p4_pass(provider, classes, pus)
        tick("P4 pass")
        qs, oracles = self._basefold(tr, F8, G8, classes, NV, rr, V, H)
        del H
        if self.prover:
            for pu in pus:
                pu.gh = None
        tick("basefold")
        # P5
        if self.prover:
            last = self.set_last(keys)
            out, tout = self.p5_pass(provider, qs, NV, last)
            self.kept = {}
            _POOL.release()
            tick("P5 pass")
            log = {}
            for k in keys:
                vals = out.pop(k)
                tr.record(vals)               # after the last challenge: recorded, not absorbed
                pth = np.zeros((0,), dtype=np.int32)
                if last[k]:                   # the set's paths: one message per tree
                    for tid in self._set_trees(self._sid(k[0])):
                        tp = tout.pop(tid)
                        tr.record_bytes(tp.astype("<i4").tobytes())
                        pth = np.concatenate([pth, tp.reshape(-1).astype(np.int32)])
                kk = k[0].split(".")[-1].rstrip("0123456789") + f"/{k[1]}"
                a = log.setdefault(kk, [0, 0, 0])
                a[0] += 4 * vals.size
                a[1] += pth.nbytes
                a[2] += self.units[k[0]].cls[k[1]].__len__()
            if os.environ.get("ZK_PCSLOG"):
                for kk, (vb, pb, nc) in sorted(log.items(), key=lambda x: -x[1][0] - x[1][1]):
                    print(f"[pcs] {kk:14s} cols {nc:6d} vals {vb / 2**20:7.2f} MiB paths {pb / 2**20:6.2f} MiB")
        else:
            self._verify_queries(tr, F8, keys, classes, NV, qs, oracles)
        return True

    # ---- the prover's passes of finish over the units (a distributed prover runs them where they live)
    def p3_pass(self, provider, r, mc, NV, pus):
        """P3: w_t = g_t(r_lo, .): the units outside segments from the provider, the PUs from their
        combined columns in host memory."""
        G8 = gops(DO)
        segn = set(self.seg_of)
        if _POOL.stream is not None:
            _POOL.stream.synchronize()
        for name, tensors in self._prov(provider, segn or None):
            if name in segn:                  # providers without skip yield every unit
                continue
            u = self.units[name]
            for c in u.cls:
                uc = self.ucs[(name, c)]
                g = G8.zeros(1 << c)
                lincomb(g, u.columns(tensors, c), uc.alpha)
                for j in range(mc[c]):
                    g = G8.fold(g, r[NV - c + j])
                uc.w = g
        for pu in pus:
            g = pu.gh.cuda(non_blocking=True)
            for j in range(mc[pu.c]):
                g = G8.fold(g, r[NV - pu.c + j])
            pu.w = g

    def p4_pass(self, provider, classes, pus):
        """P4: H_c = sum over the opening's entries lam eq(rho, r) (combined column)."""
        F8, G8 = fe(DO), gops(DO)
        segn = set(self.seg_of)
        H = {c: G8.zeros(1 << c) for c in classes}
        for pu in pus:                            # H_c += lam eq(rho, r_c) H_seg,c
            G8.axpy(H[pu.c], pu.gh.cuda(non_blocking=True), pu.sc)
        for name, tensors in self._prov(provider, segn or None):
            if name in segn:
                continue
            u = self.units[name]
            for c in u.cls:
                uc = self.ucs[(name, c)]
                coef = np.stack([np.array(F8.mul(uc.sc, F8.c(uc.alpha[:, j]))) for j in range(uc.ncols)], axis=1)
                lincomb(H[c], u.columns(tensors, c), coef)
        return H

    def p5_pass(self, provider, qs, NV, last):
        """P5: (unit, class) -> leaf values at the queries (host), tree id -> its Merkle paths (host);
        recomputed caps checked (a distributed prover runs this where the units live)."""
        out, tout, state = {}, {}, {}
        if _POOL.stream is not None:
            _POOL.stream.synchronize()
        for name, tensors in provider():
            u = self.units[name]
            sid = self._sid(name)
            if all(tid in self.kept for tid in self._set_trees(sid)):
                # stored trees: only the tiles of each column under the queries' subtrees
                # (_sub_leaves), hashed into their leaves, chained across the set's units
                for c in u.cls:
                    need, pos = self._sub_leaves(self.tree(name, c), c, qs, NV)
                    nl = torch.from_numpy(need).to(_dev())
                    qp = torch.from_numpy(pos).to(_dev())
                    sym = (nl.view(-1, 1) * 4 + torch.arange(4, device=_dev()).view(1, -1)).reshape(-1)
                    st = state.get((sid, c))
                    chain = st is not None
                    if st is None:
                        st = torch.empty((len(need), 8), dtype=torch.int32, device=_dev())
                    cols = u.columns(tensors, c)
                    vals = []
                    for i, sub in enumerate(encoded_batches(cols, c, sym, u.encode_span)):
                        leaf_state(sub, st, 1 if (i or chain) else 0)
                        vals.append(sub.view(sub.shape[0], -1, 4)[:, qp].permute(1, 0, 2))
                        del sub
                    state[(sid, c)] = st
                    out[(name, c)] = torch.cat(vals, dim=1)
                    if not last[(name, c)]:
                        continue
                    for tid in self._set_trees(sid):
                        tout[tid] = self._kept_paths(tid, state, qs, NV)
                    for cc in self._set_classes(sid):
                        state.pop((sid, cc), None)
                continue
            for c in u.cls:
                ql = torch.from_numpy(qs >> (NV - c)).pin_memory().cuda(non_blocking=True)
                # leaves of (set, class): continued across the set's units
                state[(sid, c)], out[(name, c)] = leaf_pass(u.columns(tensors, c), c, state.get((sid, c)), ql,
                                                           span=u.encode_span)
                if not last[(name, c)]:
                    continue
                for tid in self._set_trees(sid):
                    tc = self._tree_c(tid)
                    levels = self._tree_levels(tid, state)
                    lc = cap_level(1 << (tc - 1))
                    ti = torch.from_numpy(qs >> (NV - tc)).pin_memory().cuda(non_blocking=True)
                    # device results; one host transfer after the pass keeps the GPU queue fed
                    tout[tid] = (levels[lc].clone(), _paths(levels, ti, lc))
                    del levels
                for cc in self._set_classes(sid):
                    state.pop((sid, cc), None)
        assert not state
        for tid, (cap, pth) in tout.items():
            assert np.array_equal(cap.cpu().numpy().view(np.uint32), self.caps[tid]), \
                f"{tid}: recomputed tree differs"
            tout[tid] = pth.cpu().numpy()
        for k, vals in out.items():
            out[k] = vals.cpu().numpy().view(np.uint32).astype(np.int64)
        return out, tout

    def _rounds(self, tr, F8, G8, st, classes, NV, j0, j1, claim, r):
        inv2 = (P + 1) // 2
        for j in range(j0, j1):
            if self.prover:
                ev = [F8.zero, F8.zero, F8.zero]
                pairs = []                   # every active class's three dots, one host transfer
                for c in classes:
                    s = st[c]
                    if j < NV - c:
                        h = F8.smul(s["C"], inv2)
                        ev = [F8.add(e, h) for e in ev]
                    else:
                        E, V = s["E"], s["V"]
                        E0, E1 = E[:, 0::2].contiguous(), E[:, 1::2].contiguous()
                        V0, V1 = V[:, 0::2].contiguous(), V[:, 1::2].contiguous()
                        E2 = ((2 * E1.to(torch.int64) - E0.to(torch.int64)) % P).to(torch.int32)
                        V2 = ((2 * V1.to(torch.int64) - V0.to(torch.int64)) % P).to(torch.int32)
                        pairs += [(E0, V0), (E1, V1), (E2, V2)]
                if pairs:
                    ds = G8.dots(pairs)
                    for i in range(0, len(pairs), 3):
                        ev = [F8.add(ev[t], F8.c(ds[i + t])) for t in range(3)]
                evs = tr.send(np.array(ev, dtype=np.int64))
            else:
                evs = tr.send(None)
                if not (evs.shape == (3, DO)):
                    raise ValueError("proof: message shape")
            ev = [F8.c(evs[i]) for i in range(3)]
            if F8.add(ev[0], ev[1]) != claim:
                raise ValueError("pcs: cross-unit sumcheck round failed")
            x = tr.challenge(D=DO)
            r.append(x)
            claim = F8.lagrange(ev, F8.c(x))
            if self.prover:
                for c in classes:
                    s = st[c]
                    if j < NV - c:
                        s["C"] = F8.smul(s["C"], inv2)
                    else:
                        s["E"] = G8.fold(s["E"], x)
                        s["V"] = G8.fold(s["V"], x)
        return claim

    def _basefold(self, tr, F8, G8, classes, NV, rr, V, H):
        """Returns (query leaf indices, oracle info for the verifier)."""
        FL = max(0, NV - FLOG)
        if FL < 2:                  # the paper's unique-decoding lemma (GP4) needs L_f >= 2; raised, not asserted
            raise ValueError(f"pcs: final folding level {FL} < 2 (NV = {NV})")
        olv = [L for L in range(2, FL, 2)]
        join = {}
        for c in classes:
            join.setdefault(NV - c, []).append(c)
        check_fold_plan(NV, classes, FL, olv, join)
        tw_n = NV + 1
        prf = F8.one
        claim = V
        oracles = {}
        chal = []
        if self.prover:
            yc = {c: F8.c(G8.mle(H[c], rr[:, NV - c:])) for c in classes}
            Ysum = F8.zero
            for c in classes:
                if NV - c > 0:
                    Ysum = F8.add(Ysum, yc[c])
            T = G8.zeros(1 << NV)
            cw = G8.zeros(1 << (NV + 1))
            for c in join.get(0, []):
                T = G8.add(T, H[c])
                cw = G8.add(cw, codec.encode(H[c].contiguous(), c + 1, 0))
            Et = G8.eq_table(rr)
        for i in range(FL):
            ri = F8.c(rr[:, i])
            if self.prover:
                T0, T1 = T[:, 0::2].contiguous(), T[:, 1::2].contiguous()
                E0, E1 = Et[:, 0::2].contiguous(), Et[:, 1::2].contiguous()
                T2 = ((2 * T1.to(torch.int64) - T0.to(torch.int64)) % P).to(torch.int32)
                E2 = ((2 * E1.to(torch.int64) - E0.to(torch.int64)) % P).to(torch.int32)
                a = F8.mul(prf, Ysum)
                one_r = F8.sub(F8.one, ri)
                eqx = [one_r, ri, F8.sub(F8.smul(ri, 2), one_r)]
                ev = [F8.add(F8.c(G8.dot(A, B)), F8.mul(a, e)) for (A, B), e in zip(((T0, E0), (T1, E1), (T2, E2)), eqx)]
                del T0, T1, E0, E1, T2, E2
                evs = tr.send(np.array(ev, dtype=np.int64))
            else:
                evs = tr.send(None)
                if not (evs.shape == (3, DO)):
                    raise ValueError("proof: message shape")
            ev = [F8.c(evs[k]) for k in range(3)]
            if F8.add(ev[0], ev[1]) != claim:
                raise ValueError("pcs: basefold sumcheck round failed")
            x = tr.challenge(D=DO)
            xf = F8.c(x)
            chal.append(xf)
            claim = F8.lagrange(ev, xf)
            prf = F8.mul(prf, F8.eq1(ri, xf))
            L = i + 1
            if self.prover:
                T = G8.fold(T, x)
                Et = G8.fold(Et, x)
                m = cw.shape[1] // 2
                o = torch.empty((DO, m), dtype=torch.int32, device=_dev())
                kern.launch(G8.f["cw_fold"], _grid(m), NT,
                            [ptr(cw), i64(cw.stride(0)), ptr(_itw2(G8, tw_n, i)), *G8.r8(x), ptr(o),
                             i64(o.stride(0)), i64(m)])
                cw = o
                if L in olv:
                    state = torch.empty((m // 4, 8), dtype=torch.int32, device=_dev())
                    leaf_state(cw, state, 0)
                    levels = codec.merkle_levels(state)
                    lc = cap_level(m // 4)
                    tr.send_bytes(levels[lc].cpu().numpy().astype("<i4").tobytes())
                    oracles[L] = (cw, levels, lc)
                for c in join.get(L, []):
                    T = G8.add(T, H[c])
                    cw = G8.add(cw, codec.encode(H[c].contiguous(), c + 1, 0))
                    Ysum = F8.sub(Ysum, yc[c])
            elif L in olv:
                b = tr.send_bytes(None)
                oracles[L] = np.frombuffer(b, dtype="<u4").reshape(-1, 8).astype(np.uint32)
        if len(chal) != FL or sorted(oracles) != olv:   # (GP4) an oracle per even level, sent before the next fold
            raise GPCSError("pcs: fold oracles / challenges differ from the plan (GP4)")
        if self.prover:
            M = tr.send(G8.to_host(T).T).T
        else:
            M = tr.send(None).T
            if not (M.shape == (DO, 1 << (NV - FL))):
                raise ValueError("proof: message shape")
        if F8.mul(prf, F8.c(gops(DO).E.mle_eval(M, rr[:, FL:]) if FL < NV else M[:, 0])) != claim:
            raise ValueError("pcs: basefold final claim")
        if self.prover:
            tr.grind_bytes(self.grind)
        elif not tr.verify_grind_bytes(self.grind):
            raise ValueError("pcs: grinding")
        qs = tr.challenge_bits(NV - 1, self.queries)
        if self.prover:
            for L in olv:
                cw, levels, lc = oracles[L]
                li = torch.from_numpy(qs >> L).to(_dev())
                sym = (li.view(-1, 1) * 4 + torch.arange(4, device=_dev()).view(1, -1)).reshape(-1)
                tr.record(cw[:, sym].reshape(DO, -1, 4).permute(1, 0, 2).cpu().numpy().view(np.uint32).astype(np.int64))
                tr.record_bytes(_paths(levels, li, lc).cpu().numpy().astype("<i4").tobytes())
            return qs, None
        self._vb = dict(FL=FL, olv=olv, join=join, chal=chal, M=M, ocaps=oracles)
        return qs, oracles

    def _verify_queries(self, tr, F8, keys, classes, NV, qs, _):
        vb = self._vb
        FL, olv, join, chal, M = vb["FL"], vb["olv"], vb["join"], vb["chal"], vb["M"]
        Q = len(qs)
        odata = {}
        for L in olv:
            vals = tr.record(None)
            pth = _paths_msg(tr.record_bytes(None), Q, 1 << (NV - 1 - L))
            cap = vb["ocaps"][L]
            _expect(np.shape(vals) == (Q, DO, 4) and cap.shape == (_cap_rows(1 << (NV - 1 - L)), 8),
                    "pcs: oracle opening shape")
            if mhash.poseidon():
                if not mhash.paths(mhash.leaves(vals), pth, qs >> L, cap).all():
                    raise ValueError("pcs: oracle merkle path")
            for qi in range(Q if not mhash.poseidon() else 0):
                li = int(qs[qi]) >> L
                if not _check_path(leaf_digest_host(vals[qi]), pth[qi], li, cap):
                    raise ValueError("pcs: oracle merkle path")
            odata[L] = vals
        inj = {c: np.zeros((Q, DO, 4), dtype=np.int64) for c in classes}
        last = self.set_last(keys)
        hpart = {}                     # (set, class) -> leaf digests of the set's units so far
        for ki, k in enumerate(keys):
            if SEG_HOOK[0] is not None:            # zk/recur/segrec.py: units in groups of a segmented recording
                SEG_HOOK[0](ki, len(keys), inj)
            uc = self.ucs[k]
            name, c = k
            vals = tr.record(None)
            _expect(np.shape(vals) == (Q, uc.ncols, 4), "pcs: leaf opening shape")
            sid = self._sid(name)
            if mhash.poseidon():
                hpart[(sid, c)] = mhash.leaves(vals, hpart.get((sid, c)))
            else:
                prev = hpart.get((sid, c), [None] * Q)
                hpart[(sid, c)] = [leaf_digest_host(vals[qi], prev[qi]) for qi in range(Q)]
            if last[k]:
                for tid in self._set_trees(sid):
                    tc = self._tree_c(tid)
                    mixed = self._mixed(sid)[1] if tid[0] == "T" else [tc]
                    pth = _paths_msg(tr.record_bytes(None), Q, 1 << (tc - 1))
                    cap = self.caps[tid]
                    _expect(cap.shape == (_cap_rows(1 << (tc - 1)), 8), "pcs: cap size")
                    if mhash.poseidon():
                        dig = {cc: hpart.get((sid, cc)) for cc in mixed}
                        if not mhash.paths(dig[tc], pth, qs >> (NV - tc), cap, tc, dig).all():
                            raise ValueError(f"pcs: merkle path {name}/{tc}")
                    for qi in range(Q if not mhash.poseidon() else 0):
                        li = int(qs[qi]) >> (NV - tc)
                        if not _check_mixed([hpart[(sid, cc)][qi] if (sid, cc) in hpart else None
                                             for cc in range(tc + 1)], tc, mixed, pth[qi], li, cap):
                            raise ValueError(f"pcs: merkle path {name}/{tc}")
                for cc in self._set_classes(sid):
                    hpart.pop((sid, cc), None)
            inj[c] = _acc_leaves(inj[c], uc.coef, vals)
        if SEG_HOOK[0] is not None:
            SEG_HOOK[0](None, len(keys), inj)
        _fold_checks(F8, qs, NV, FL, olv, join, chal, M, odata, inj)


def _fold_checks(F8, qs, NV, FL, olv, join, chal, M, odata, inj):
    """BaseFold query checks: fold each query's opened symbols (with the injected classes) down the
    levels against the oracle openings and the final codeword."""
    Q = len(qs)
    check_fold_plan(NV, sorted(inj), FL, olv, join)     # (GP3) every class added by L_f, no oracle at L_f
    tw = rs.twiddles(NV + 1)
    Menc = rs.encode_ref(M, NV - FL + 1)            # (8, 2^(NV-FL+1))
    inv2 = (P + 1) // 2
    for qi in range(Q):
        q = int(qs[qi])
        base, held = 4 * q, [F8.zero] * 4
        for c in join.get(0, []):
            held = [F8.add(h, F8.c(inj[c][qi, :, s])) for s, h in enumerate(held)]
        for L in range(FL):
            nh = []
            for t in range(len(held) // 2):
                a, b = held[2 * t], held[2 * t + 1]
                s = base // 2 + t
                f0 = F8.smul(F8.add(a, b), inv2)
                f1 = F8.smul(F8.sub(a, b), pow(2 * int(tw[L][s]) % P, P - 2, P))
                nh.append(F8.add(f0, F8.mul(chal[L], F8.sub(f1, f0))))
            held, base = nh, base // 2
            Ln = L + 1
            if Ln in olv:
                ov = odata[Ln][qi]
                ob = 4 * (q >> Ln)
                if F8.c(ov[:, base - ob]) != held[0]:
                    raise ValueError("pcs: fold consistency")
                held, base = [F8.c(ov[:, s]) for s in range(4)], ob
            for c in join.get(Ln, []):
                cb = 4 * (q >> Ln)
                held = [F8.add(h, F8.c(inj[c][qi, :, base - cb + s])) for s, h in enumerate(held)]
        for s, h in enumerate(held):
            if F8.c(Menc[:, base + s]) != h:
                raise ValueError("pcs: final codeword consistency")


def _acc_leaves(acc, coef, vals):
    """acc (Q, 8, 4) + _combine_leaves(coef, vals)."""
    return (acc + _combine_leaves(coef, vals)) % P


def _expect(cond, msg):
    if not cond:
        raise ValueError(msg)


def _cap_rows(nleaves):
    """Entries of the cap of a tree with nleaves leaves."""
    return nleaves >> cap_level(nleaves)


def _paths_msg(b, Q, nleaves):
    """Q Merkle paths of a tree with nleaves leaves from a message: (Q, depth, 8), the depth fixed
    by the tree (a path of another length is a rejection, not an index error)."""
    depth = cap_level(nleaves)
    _expect(len(b) == Q * depth * 32, "pcs: merkle path length")
    return np.frombuffer(b, dtype="<u4").reshape(Q, depth, 8)


def _combine_leaves(coef, vals):
    """coef (8, n) Fo, vals (Q, n, 4) base -> (Q, 8, 4) = sum_k coef[:, k] vals[:, k, :]."""
    co = np.asarray(coef, dtype=np.int64) % P
    v = np.asarray(vals, dtype=np.int64) % P
    lo, hi = v & 0xFFFF, v >> 16
    out = np.zeros((v.shape[0], DO, 4), dtype=np.int64)
    for i in range(0, co.shape[1], 1 << 15):
        cs = co[:, i:i + (1 << 15)]
        a = np.einsum("dk,qks->qds", cs, lo[:, i:i + (1 << 15)]) % P
        b = np.einsum("dk,qks->qds", cs, hi[:, i:i + (1 << 15)]) % P
        out = (out + a + b * 65536) % P
    return out
