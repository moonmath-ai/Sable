"""Multi-GPU prover for the GLM-5.3-Flash proof (glmproof.py): one process per card.

Rank r owns a contiguous range of layers (rank 0 also the embedding, the last rank the head) and
runs, for its range, the commit pass (witnesses, Merkle caps, LogUp multiplicities), the prove pass
(its work-unit forks, seeded by the main transcript after the commit phase) and its share of the
PCS opening passes (P3 / P4 / P5 of gpcs.finish).  Rank 0 is also the coordinator: it holds the
main transcript, absorbs every rank's caps in the global commit order (the transcript bytes are
those of a single-card proof), merges the multiplicity chunks, draws the challenges, joins the
forks, runs the table side and the cross-unit PCS rounds, and assembles the proof.  The proof has
the single-card format, so the verifier is glmproof.GLMProof(...).run() unchanged.

Claims cross ranks at one place: a rank's lowest layer claims the previous layer's last mix group
"{a-1}.f.mix" (the streams it reads).  The owner opens that group (fork M{a-1}) last, with these
claims put before its own, in the order of a single-card prover.

usage (bench): python scripts_glm_dist.py tiny 4 256 8 NGPU [verify]"""
import os
import time
import traceback
import numpy as np


def layer_ranges(L, nw):
    """Contiguous layer ranges [a, b) for nw ranks; the extra layers go to the last ranks (rank 0 also
    coordinates and runs fork tab)."""
    base, extra = divmod(L, nw)
    out, a = [], 0
    for r in range(nw):
        b = a + base + (1 if r >= nw - extra else 0)
        out.append((a, b))
        a = b
    return out


# commit / prove seconds of a layer at T = 16384 on 8 cards (measured 2026-11-01), by kind (mla, moe)
LAYER_COST = {(False, False): (10.6, 32.8), (False, True): (12.8, 42.2), (True, False): (13.0, 40.0),
              (True, True): (17.1, 48.3)}
TAB_COST = 35.0          # rank 0 also runs fork tab in the prove pass
RUN_COST = 1.5           # a rank's extra run of layers: an input to receive, a top group opened after the others
ASSIGN_STARTS = 12       # random starts of layer_assignment's local search


def runs_of(layers):
    """Maximal runs [a, b) of consecutive layers in a sorted list."""
    out = []
    for l in layers:
        if out and out[-1][1] == l:
            out[-1] = (out[-1][0], l + 1)
        else:
            out.append((l, l + 1))
    return out


def layer_assignment(cfg, ids, nw):
    """The layers (positions 0 .. len(ids)-1) each rank owns: any sets, not only contiguous ranges, so
    that the slowest rank's commit and prove passes are as short as the layers' costs allow (whole
    layers of different kinds pack better than contiguous ranges).  Rank 0 keeps layer 0 (the
    embedding, next to the coordinator).  Deterministic: every process computes the same."""
    L = len(ids)
    if os.environ.get("ZK_LAYER_ASSIGN"):        # e.g. "0,2;1,3": rank 0 layers 0 and 2, rank 1 layers 1 and 3
        out = [sorted(int(x) for x in part.split(",")) for part in os.environ["ZK_LAYER_ASSIGN"].split(";")]
        assert len(out) == nw and sorted(sum(out, [])) == list(range(L)) and 0 in out[0], out
        return out
    if nw == 1:
        return [list(range(L))]
    cost = [LAYER_COST[(bool(cfg.is_mla(l)), bool(cfg.is_moe(l)))] for l in ids]
    own = [r for r, (a, b) in enumerate(layer_ranges(L, nw)) for _ in range(a, b)]

    def score(own):
        c, p, n = [0.0] * nw, [TAB_COST] + [0.0] * (nw - 1), [0] * nw
        for l, r in enumerate(own):
            c[r] += cost[l][0]
            p[r] += cost[l][1]
            n[r] += 1
        if min(n) == 0:
            return (float("inf"), 0.0)
        runs = sum(1 for l in range(L) if l == 0 or own[l - 1] != own[l])
        # the slowest ranks' total, then the spread (ties at the maximum: moving one layer must still count)
        return (max(c) + max(p) + RUN_COST * (runs - nw), sum(x * x for x in c) + sum(x * x for x in p))
    import random

    def descend(own):
        best = score(own)
        improved = True
        while improved:
            improved = False
            for l in range(1, L):                       # moves of one layer
                for r in range(nw):
                    if r != own[l]:
                        o, own[l] = own[l], r
                        v = score(own)
                        if v < best:
                            best, improved = v, True
                        else:
                            own[l] = o
            for l1 in range(1, L):                      # swaps of two layers
                for l2 in range(l1 + 1, L):
                    if own[l1] != own[l2]:
                        own[l1], own[l2] = own[l2], own[l1]
                        v = score(own)
                        if v < best:
                            best, improved = v, True
                        else:
                            own[l1], own[l2] = own[l2], own[l1]
        return best, own
    # local descents from the contiguous split and from fixed-seed random ones (deterministic)
    best = descend(own)
    rng = random.Random(0)
    for _ in range(ASSIGN_STARTS):
        st = [0] + [rng.randrange(nw) for _ in range(L - 1)]
        cand = descend(st)
        if cand[0] < best[0]:
            best = cand
    own = best[1]
    return [[l for l in range(L) if own[l] == r] for r in range(nw)]


def _limb_digest(t):
    """Digest of a layer boundary's host limbs (Xh, Xl), hashed in place."""
    import hashlib
    h = hashlib.sha256()
    for x in t:
        h.update(memoryview(x.numpy()))
    return h.hexdigest()[:16]


# =================================================================== a rank's work
class Rank:
    """One rank's share of the proof (in its own process, on its own card)."""

    def __init__(self, rank, nw, spec):
        import torch
        self.rank, self.nw, self.spec = rank, nw, spec
        self.B, self.S = int(spec.get("B", 1)), int(spec["T"])     # B sequences of S = spec T tokens
        torch.cuda.set_device(0)
        torch.set_num_threads(max(1, (os.cpu_count() or nw) // nw))   # ranks share the host's cores
        self.coord = rank == 0               # the coordinator's rank: the table unit
        self.x_in = {}                       # the forward pass's input of each run of the rank's layers
        if spec["kind"] == "tiny":
            M, toks, targets, cb = build_model(spec)
            self.M, self.toks, self.cb = M, toks, cb
            self.full = dict(enumerate(M.layers))           # as a real rank's layers (glmeval)
            self.finalize(targets=targets)
        else:
            self.build_real()

    # ------------------------------------------------------------ the real model: this rank's layers
    def build_real(self):
        """Build (quantize) this rank's layers from the checkpoint, kept in pinned host memory; the
        static exponents are calibrated later, in rank order (calibrate)."""
        import math
        import torch
        from . import glm_ref as R
        from . import glm_model as G
        from scripts_glm_ref import wiki_tokens
        spec = self.spec
        cfg = R.GLM53
        self.layer_ids = ([int(x) for x in spec["L"].split(",") if x] if "," in spec["L"]
                          else list(range(int(spec["L"]))))
        self.set_layers(cfg, len(self.layer_ids))
        T = spec["T"]
        off = int(os.environ.get("ZK_TOK_OFFSET", str(T)))
        self.calib = wiki_tokens(T, 0)
        toks = (wiki_tokens(T, off) if self.B == 1                     # B sequences: consecutive windows
                else torch.stack([wiki_tokens(T, off + b * T) for b in range(self.B)]))
        self.toks = toks.cuda()
        self.cb = 10
        self.get = R.ckpt_get(R.Ckpt())
        M = G.GModel(cfg)
        M.f_h, M.Qr_seed = 15, 1234
        self.Qr = G.rot(cfg.d, M.Qr_seed, "cuda")
        self.sq = math.sqrt(cfg.d) / 127.0
        if self.first:
            emb = self.get("embed_tokens.weight").float().cuda()
            M.emb = torch.round((emb @ self.Qr) * (1 << M.f_h)).clamp(G.AMIN, G.AMAX).to(torch.int32)
            del emb
        self.full = {}
        for pos in self.layers:
            Ly = G.build_layer(M, self.get, self.layer_ids[pos], self.Qr, "cuda", self.sq)
            self.full[pos] = G.layer_to(Ly, "cpu")
            del Ly
        if self.last:
            gF = self.get("norm.weight").float().cuda()
            Wlm = G._lin(self.get, "lm_head.weight", self.Qr, gF, "cuda", self.sq)
            M.Wlm, e_ = G.qcols(Wlm, per_tensor=True)
            M.eWlm = int(e_[0])
            M.Kz = -8 - M.eWlm
        self.M = M
        if self.B * T >= 2048 and not spec.get("eval"):   # the witness is parked from 2048 rows (glmproof.GLMProof)
            from . import glm as GL
            GL.reserve_pools(self.B * T)
        self.memlog("built")

    def set_layers(self, cfg, L):
        """The rank's layers (layer_assignment), their runs, and its roles: first owns layer 0 (the
        embedding), last owns layer L - 1 (the head)."""
        ids = getattr(self, "layer_ids", None) or list(range(L))
        self.layers = layer_assignment(cfg, ids, self.nw)[self.rank]
        self.runs = runs_of(self.layers)
        self.first, self.last = 0 in self.layers, L - 1 in self.layers

    def owned_layers(self):
        return self.layers

    def set_tokens(self, toks):
        """Another proof's tokens (a kept pool, MainProver): the forward inputs of the last proof dropped."""
        self.toks = toks.cuda()
        self.x_in = {}
        self.top_tensors = {}

    def pools_release(self):
        """The host pools dropped between proofs (a service lends their ~96 GiB per rank to the recursion)."""
        import gc
        from . import glm as GL
        GL.WITPOOL.release()
        GL.TENPOOL.release()
        gc.collect()

    def pools_reserve(self):
        """The host pools allocated again (in the background; the proof's first take() waits for them)."""
        from . import glm as GL
        if not GL.WITPOOL.chunks and self.B * self.spec["T"] >= 2048 and not self.spec.get("eval"):
            GL.reserve_pools(self.B * self.spec["T"])

    def memlog(self, what):
        from .glmproof import memlog
        memlog(f"rank {self.rank} {what}")

    def calib_input(self):
        from . import glm_model as G
        self.M.cal.on = True
        return G.embed(self.M, self.calib.cuda()).cpu()

    def calibrate(self, Xc, attrs_in, a, b):
        """Run the calibration stream through the rank's run of layers [a, b) (static exponents set).
        attrs_in: the model-wide values calibration accumulates over the earlier layers (E_attn, the
        running max of the MLA query exponents), so each layer is calibrated as in a single-card quantize."""
        import torch
        from . import glm_model as G
        M = self.M
        for k, v in attrs_in.items():
            setattr(M, k, v)
        M.cal.on = True
        X = Xc.cuda()
        self.cal_fields = getattr(self, "cal_fields", {})
        for pos in range(a, b):
            before = {k: v for k, v in vars(self.full[pos]).items() if k not in G.BIG}
            Ly = G.layer_to(self.full[pos], "cuda")
            X = G.layer_forward(M, Ly, X)
            G.update_small(self.full[pos], Ly)               # calibration sets layer fields
            self.cal_fields[pos] = {k: v for k, v in vars(self.full[pos]).items()
                                    if k not in G.BIG and (k not in before or _differs(before[k], v))}
            del Ly
        M.cal.on = False
        torch.cuda.synchronize()
        torch._C._host_emptyCache()                         # freed pinned blocks back to the OS
        attrs = {k: getattr(M, k) for k in ("E_attn", "attn_scale") if hasattr(M, k)}
        cal = {k: (v.cpu() if hasattr(v, "is_cuda") else v) for k, v in M.cal.e.items()}
        self.memlog("calibrated")
        return X.cpu(), cal, attrs

    # ------------------------------------------------------------ calibration cache
    def _cal_file(self):
        return os.path.join(cal_dir(self.spec), "layers_" + "_".join(str(self.layer_ids[p]) for p in self.layers) + ".pt")

    def save_cal(self, cal):
        """This rank's calibration (the fields it set on its layers and its exponents) to the cache."""
        import torch
        f = self._cal_file()
        os.makedirs(os.path.dirname(f), exist_ok=True)
        torch.save({"fields": {self.layer_ids[pos]: _to_cpu(v) for pos, v in self.cal_fields.items()},
                    "cal": cal}, f + ".tmp")
        os.replace(f + ".tmp", f)

    def load_cal(self):
        """The cached calibration of this rank's layers applied (None when there is none)."""
        import torch
        from . import glm_model as G
        f = self._cal_file()
        if not os.path.exists(f):
            return None
        d = torch.load(f, weights_only=False)
        for pos in self.layers:
            for k, v in d["fields"][self.layer_ids[pos]].items():
                setattr(self.full[pos], k, G._to(v, "cpu", True))
        self.M.cal.e.update(d["cal"])
        return d["cal"]

    def set_attrs(self, attrs):
        """The model-wide calibrated values, before the forward pass."""
        for k, v in attrs.items():
            setattr(self.M, k, v)

    def light(self):
        from . import glm_model as G
        return {pos: G.light_layer(self.full[pos]) for pos in self.layers}

    def embed_tokens(self):
        from . import glm_model as G
        return G.embed(self.M, self.toks.reshape(-1)).cpu()

    def forward(self, X, a, b):
        """The proof tokens' streams through the rank's run of layers [a, b); the input is kept (boundary)."""
        from . import glm_model as G
        import torch
        lt = os.environ.get("ZK_LAYERT") == "1"         # per-layer forward times (GPU-synchronized)
        if lt:
            t0 = time.time()
        self.x_in[a] = X
        X = X.cuda().to(torch.int64)
        if lt:
            torch.cuda.synchronize()
            t1 = tl = time.time()
            print(f"[fwd] rank {self.rank} layers {a}-{b - 1}: input {tuple(X.shape)} {X.dtype} to card "
                  f"{t1 - t0:.2f}s", flush=True)
        for pos in range(a, b):
            Ly = G.layer_to(self.full[pos], "cuda")
            if lt:
                torch.cuda.synchronize()
                tw = time.time()
            X = G.layer_forward_b(self.M, Ly, X, self.S)
            if lt:
                torch.cuda.synchronize()
                now = time.time()
                kind = ("MLA" if Ly.mla else "KDA") + ("+MoE" if Ly.moe else "+MLP")
                print(f"[fwd] rank {self.rank} layer {pos} "
                      f"{kind} {now - tw:.2f}s (weights to card {tw - tl:.2f}s)", flush=True)
                tl = now
        self.memlog("forward")
        if lt:
            t2 = time.time()
        # the streams between ranks as int32 (half the copies: a layer's output is clamped to A, 24 bits)
        assert X.dtype == torch.int64 and int(X.min()) >= -(1 << 31) and int(X.max()) < 1 << 31
        Xc = X.to(torch.int32).cpu()
        if lt:
            print(f"[fwd] rank {self.rank} output to host {time.time() - t2:.2f}s", flush=True)
        ev = getattr(self, "_fwd_done", None)
        if ev is not None and a in ev:                 # ZK_COMMIT_OVERLAP: the commit thread may take this run
            ev[a].set()
        return Xc

    def forward_chunk(self, X, a, b, c0, c1, last):
        """ZK_FWD_CHUNK (the pipelined forward pass, fwd_pipeline): rows [c0, c1) of each of the B sequences
        (B (c1 - c0) rows, b-major) through the rank's run of layers [a, b), continuing each layer's mixer
        from the run's caches of the earlier chunks (glm_model.layer_forward_b): the same integers as
        forward() on the whole sequences, since F_O is causal.  The chunk is written into the run's
        whole-sequence input x_in[a] (the commit pass and the boundary check read it as forward()'s); after
        the last chunk the caches are dropped and the run's commit event set."""
        import torch
        from . import glm_model as G
        dev = getattr(self, "fdev", "cuda")             # "cpu": tests (layers used where they are)
        lt = os.environ.get("ZK_LAYERT") == "1"
        t0 = time.time()
        B, S, n = self.B, self.S, c1 - c0
        sh = tuple(X.shape[1:])
        assert X.shape[0] == B * n and 0 <= c0 < c1 <= S
        if c0 == 0:
            self.x_in[a] = torch.empty((B * S,) + sh, dtype=X.dtype)
            self._fcache = getattr(self, "_fcache", None) or {}
            self._fcache[a] = {pos: [{} for _ in range(B)] for pos in range(a, b)}
            self._fnext = getattr(self, "_fnext", None) or {}
            self._fnext[a] = 0                          # (a failed earlier pass may have left its count)
        assert self._fnext.get(a, 0) == c0, f"rank {self.rank}: run {a} got rows {c0}.. out of order"
        self._fnext[a] = c1
        self.x_in[a].view(B, S, *sh)[:, c0:c1] = X.view(B, n, *sh)
        X = X.to(dev).to(torch.int64)
        for pos in range(a, b):
            Ly = self.full[pos] if dev == "cpu" else G.layer_to(self.full[pos], dev)
            X = G.layer_forward_b(self.M, Ly, X, n, self._fcache[a][pos])
            del Ly
        assert X.dtype == torch.int64 and int(X.min()) >= -(1 << 31) and int(X.max()) < 1 << 31
        Xc = X.to(torch.int32).cpu()
        del X
        if lt:
            pk = f", card peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB" if dev != "cpu" else ""
            print(f"[fwd] rank {self.rank} layers {a}-{b - 1} rows {c0}-{c1 - 1}: {time.time() - t0:.2f}s{pk}",
                  flush=True)
        if last:
            assert c1 == S
            del self._fcache[a], self._fnext[a]
            self.memlog(f"forward {a}-{b - 1}")
            ev = getattr(self, "_fwd_done", None)
            if ev is not None and a in ev:             # ZK_COMMIT_OVERLAP: the commit thread may take this run
                ev[a].set()
        return Xc

    def scalars(self):
        return {k: getattr(self.M, k) for k in ("f_h", "Qr_seed", "eWlm", "Kz", "E_attn", "attn_scale")
                if hasattr(self.M, k)}

    # ------------------------------------------------------------ accuracy evaluation (zk/glmeval.py)
    def eval_step(self, job):
        """One pipeline step of glmeval: a batch of sequences (token tensors on the first rank, residual
        streams after it) through the layers [a, b), each layer's weights moved to the card once for
        the batch.  With job["score"] (the last rank) the streams become scores instead (_score)."""
        import torch
        from . import glm_model as G
        M = self.M
        Xs = [G.embed(M, t.cuda()) for t in job["toks"]] if "toks" in job else \
            [X.cuda() if torch.is_tensor(X) else X for X in job["X"]]
        for pos in range(job["a"], job["b"]):
            Ly = G.layer_to(self.full[pos], "cuda")
            Xs = _layer_seqs_or_fail(M, Ly, Xs, self.layer_ids[pos] if hasattr(self, "layer_ids") else pos)
            del Ly
        if job.get("score") is None:
            return [X.cpu() if torch.is_tensor(X) else X for X in Xs]
        out = [self._score(X, job["score"], i) if torch.is_tensor(X) else X for i, X in enumerate(Xs)]
        torch.cuda.empty_cache()
        return out

    def dec_step(self, job):
        """One pipeline step of greedy generation (glmeval.Generator): new rows of sequences job["ids"]
        (tokens on the first rank, streams after it) through the layers [a, b) with the sequences' caches
        (glmdecode); the rank's layers stay on the card.  The last rank returns each sequence's next
        token (the greedy choice at its last row)."""
        import torch
        from . import glm_model as G, glmdecode as Dc
        M = self.M
        if not hasattr(self, "dec_layers"):
            self.dec_layers, self.dec_cache = {}, {}
        Xs = [G.embed(M, t.cuda()) for t in job["toks"]] if "toks" in job else \
            [X.cuda() if torch.is_tensor(X) else X for X in job["X"]]
        for pos in range(job["a"], job["b"]):
            if pos not in self.dec_layers:
                self.dec_layers[pos] = G.layer_to(self.full[pos], "cuda")
            caches = [self.dec_cache.setdefault((sid, pos), {}) for sid in job["ids"]]
            Xs = Dc.layer_new(M, self.dec_layers[pos], Xs, caches)
        if not job.get("head"):
            return [X.cpu() if torch.is_tensor(X) else X for X in Xs]
        return [int(G.head(M, X[-1:])[0].argmax()) if torch.is_tensor(X) else X for X in Xs]

    def dec_free(self, ids):
        """Drop the caches of finished sequences."""
        for k in [k for k in getattr(self, "dec_cache", {}) if k[0] in ids]:
            del self.dec_cache[k]

    def _score(self, X, sc, i):
        """("next", targets): next-token NLL sum, count, correct greedy predictions of a window;
        ("last", ids): the logits of ids and the greedy token at the last position."""
        import torch
        from . import glm_model as G
        if sc[0] == "next":
            tgt = sc[1][i].cuda()
            n = X.shape[0] - 1
            nll, ok = 0.0, 0
            for s in range(0, n, 256):
                z = G.head(self.M, X[s:min(s + 256, n)]).double() / 256
                t = tgt[s:s + z.shape[0]]
                nll += float(torch.nn.functional.cross_entropy(z, t, reduction="sum"))
                ok += int((z.argmax(1) == t).sum())
            return nll, n, ok
        z = G.head(self.M, X[-1:]).double()[0] / 256
        return z[torch.tensor(sc[1], device=z.device)].tolist(), int(z.argmax())

    def head(self, X, ngen):
        """The greedy targets: each sequence's last ngen rows (B > 1: (B, ngen))."""
        import torch
        from . import glm_model as G
        if self.B == 1:
            T = X.shape[0]
            return G.head(self.M, X[T - ngen:].cuda().to(torch.int64)).argmax(dim=1).cpu()
        Xs = X.reshape(self.B, self.S, *X.shape[1:])[:, self.S - ngen:].reshape(self.B * ngen, *X.shape[1:])
        return G.head(self.M, Xs.cuda().to(torch.int64)).argmax(dim=1).reshape(self.B, ngen).cpu()

    def finalize(self, cal=None, light=None, attrs=None, targets=None):
        """With the whole model's calibration and the other ranks' light layers: the table and the
        rank's GLMProof."""
        import torch
        from . import glm_model as G
        from . import gtables as gt
        from .glmproof import GLMProof
        from .proto import Ctx
        from .transcript import Transcript
        M = self.M
        if light is not None:
            M.cal.e.update({k: (v.cuda() if hasattr(v, "is_cuda") else v) for k, v in cal.items()})
            for k, v in (attrs or {}).items():
                setattr(M, k, v)
            M.layers = [self.full[pos] if pos in self.full else light[pos] for pos in sorted(light)]
        if targets is None:                 # ZK_COMMIT_OVERLAP: finalized before the forward pass; set_targets later
            ng = self.spec["ngen"]
            targets = torch.zeros((self.B, ng) if self.B > 1 else (ng,), dtype=torch.long)
        self.targets = targets.cuda()
        self.gt = gt.GTab(M)
        self.gt.use()
        self.ctx = Ctx("commit", Transcript(b"rank%d" % self.rank, 4), 4)
        self.ctx.chunks.shared = True       # handed to the coordinator (commit)
        self.pr = GLMProof(self.ctx, M, self.gt, self.toks, self.targets, cb=self.cb)
        self.pr.declare()
        # the coordinator's NV includes the LogUp multiplicity units (class min(LOG_ROWS, cmax)), which
        # ranks do not declare: every rank folds at that NV
        from . import tables as tb
        from .gpcs import CMIN
        pcs = self.ctx.pcs
        pcs.nv_fixed = max(min(max(tb.LOG_ROWS, CMIN), pcs.cmax), pcs.NV)
        self.set_layers(M.cfg, self.pr.L)
        self.groups = self._owned()
        self.top_tensors = {}
        self.memlog("finalized")

    # ------------------------------------------------------------ ownership
    def _owned(self):
        pr = self.pr
        out = []
        for l in self.layers:
            out += pr.wgroups(l)
        if self.last:
            out.append("Wlm")
        if self.first:
            out += ["emb", "emb.g"]
        for l in self.layers:
            out += pr.groups(l)
        if self.last:
            out.append("fin")
        return out

    def not_owned(self):
        own = set(self.groups)
        names = set(self.ctx.groups) - own
        return names | {f"mult{i}" for i in range(self.ctx.chunks.n())}

    def provider(self, skip=None):
        """The rank's groups' tensors, packed as the PCS lays them out (Ctx.finish does the same)."""
        for g, t in self.pr.provider((skip or set()) | self.not_owned()):
            yield g, self.ctx._ptensors(t)

    # ------------------------------------------------------------ commit pass
    def layer_time(self, what, l, t0):
        """ZK_LAYERT=1: print layer l's time in pass `what` (GPU-synchronized); returns the new start."""
        if os.environ.get("ZK_LAYERT") == "1":
            import torch
            torch.cuda.synchronize()
            now = time.time()
            Ly = self.pr.M.layers[l]
            kind = ("MLA" if Ly.mla else "KDA") + ("+MoE" if Ly.moe else "+MLP")
            print(f"[layer] {what} rank {self.rank} layer {self.layer_ids[l] if hasattr(self, 'layer_ids') else l} "
                  f"{kind} {now - t0:.1f}s at {now:.1f}", flush=True)
            return now
        return t0

    def commit(self):
        """Caps of the rank's groups, its LogUp chunks, and the boundary limbs of its last layer.  The witness
        checks (model.check) are collected on the device and read once per layer (DEFER_WIT)."""
        with _wit_checks():
            return self._commit()

    def _commit(self):
        import torch
        from . import glm_model as G
        from . import tables as tb
        from .llm import rm
        from .glmproof import HostWit, host_limbs
        from . import glm as GL
        ctx, pr = self.ctx, self.pr
        t0 = time.time()
        ctx.mode = "commit"
        own = set(self.groups)
        for g in pr.wgroups():
            if g in own:
                ctx.commit(g, pr.weight_tensors(g))
        if os.environ.get("ZK_LAYERT") == "1":
            torch.cuda.synchronize()
            print(f"[layer] commit rank {self.rank} weights {time.time() - t0:.1f}s", flush=True)
        if self.first:
            ctx.commit("emb.g", {"emb.Xh": rm(pr.emb_data()[0], self.cb)})
        from concurrent.futures import ThreadPoolExecutor
        b_in_th = {}                         # each run's input boundary digest (boundary check), next to the layers
        ev = getattr(self, "_fwd_done", None)
        for a, b in self.runs:
            if ev is not None and a in ev:
                _wait(ev[a], f"rank {self.rank}: the forward pass of layers from {a}")
            X = self.input_of(a)
            if a > 0:
                b_in_th[a] = ThreadPoolExecutor(1).submit(_limb_digest, pr.bnd[a - 1])
            tl = time.time()
            for l in range(a, b):
                Xn = pr.set_wit(l, X)
                if os.environ.get("ZK_LAYERT") == "1":       # the witness (and next input) vs steps + commits
                    torch.cuda.synchronize()
                    print(f"[layer] commit rank {self.rank} layer pos {l} set_wit {time.time() - tl:.2f}s",
                          flush=True)
                pr.layer_steps(l)
                for g in pr.groups(l):
                    ctx.commit(g, pr.group_tensors(l, g))
                w = pr.wit[l]["mixf"]
                pr.bnd[l] = host_limbs(w["Xh"], w["Xl"])
                X = Xn
                _flush_wit()                 # layer l's witness checks (before anything of it leaves the rank)
                tl = self.layer_time("commit", l, tl)
        if self.last:
            if ev is not None:
                _wait(self._tgt, f"rank {self.rank}: the targets")
            pr.fin_wit(X)
            pr.fin_steps()
        if self.first:
            pr.emb_steps()
        if self.last:
            ctx.commit("fin", pr.fin_tensors())
        _flush_wit()
        pr.keep_wit()
        pr.wit = {}
        HostWit.clear_cache()
        tb.check_counts()
        ctx.chunks.finish()
        caps = {g: ctx.pcs.cap_bytes(g) for g in self.groups}
        mcaps = self.mult_caps()
        # handed to the coordinator (the rank keeps only their number: not_owned)
        store, ctx.chunks.store = ctx.chunks.store, [None] * len(ctx.chunks.store)
        self.mstore = store                  # shared with the coordinator (shared memory): the rank's P3-P5 of them
        # boundary check: the limbs each run's last layer committed, and those its first layer read
        b_out = {b - 1: _limb_digest(pr.bnd[b - 1]) for a, b in self.runs}
        b_in = {a: f.result() for a, f in b_in_th.items()}
        from .gpcs import noncanon_check
        from . import glm as GL
        noncanon_check()                    # the rank's committed columns were canonical field values
        return dict(caps=caps, mcaps=mcaps, store=store, assign=dict(ctx.chunks.assign), t=time.time() - t0,
                    moe_shift_max=GL.MOE_SHIFT_MAX[0],
                    b_out=b_out, b_in=b_in, tm=dict(pr.tm.t))

    def commit_start(self, defer=False):
        """ZK_COMMIT_OVERLAP=1: the commit pass on a thread, started after finalize and before the forward
        pass; each run of layers is committed once its forward is done (forward sets the run's event), the
        head once set_targets.  The commits are the same as commit()'s, only earlier: the proof is unchanged."""
        import threading
        self._fwd_done = {a: threading.Event() for a, b in self.runs if a > 0}
        self._defer = defer
        self._tgt = threading.Event()
        self._cres = {}

        def run():
            try:
                if getattr(self, "_defer", False):   # ZK_COMMIT_OVERLAP=last: no forward pass after the commit on this card
                    for e in self._fwd_done.values():
                        e.wait()
                self._cres["v"] = self.commit()
            except BaseException:            # noqa: BLE001 (re-raised by commit_join)
                self._cres["e"] = traceback.format_exc()
        self._cth = threading.Thread(target=run, daemon=True)
        self._cth.start()

    def set_targets(self, targets):
        self.targets = targets.cuda()
        self.pr.targets = self.targets.reshape(-1)
        self._tgt.set()

    def commit_join(self):
        self._cth.join()
        self._fwd_done, self._tgt, self._cth = None, None, None
        if "e" in self._cres:
            raise RuntimeError("commit thread failed:\n" + self._cres["e"])
        return self._cres.pop("v")

    def mult_caps(self):
        """The caps of the rank's LogUp multiplicity chunks, committed here (each chunk is a unit of its
        own, so its caps depend on its column alone): the ranks commit theirs in parallel and the
        coordinator absorbs them in the global order instead of committing every chunk itself."""
        from . import logup
        from . import tables as tb
        ctx, pcs = self.ctx, self.ctx.pcs
        ch = logup.Chunks(logup.GLM_LIMIT)
        ch.store = ctx.chunks.store
        out = []
        for j in range(len(ch.store)):
            nm = f"_mcap{j}"                       # a scratch unit, forgotten once its caps are read
            ctx.group(nm, [(nm, 1, tb.LOG_ROWS)])
            ctx.commit(nm, {nm: ch.get(j)})
            out.append(pcs.cap_bytes(nm))
            for tid in pcs._set_trees(pcs._sid(nm)):
                pcs.caps.pop(tid, None)
                pcs.kept.pop(tid, None)
            del pcs.units[nm], ctx.groups[nm], ctx.tinfo[nm]
            pcs.order.remove(nm)
        return out

    def input_of(self, a):
        """The streams entering layer a (the tiny model: recomputed here; pr.bnd[a - 1] set)."""
        import torch
        from . import glm_model as G
        from . import gadgets as gd
        from . import glm as GL
        from .glmproof import host_limbs
        pr = self.pr
        if a == 0:
            return pr.layer_input(0)
        if a in self.x_in:                                   # from the forward pipeline (int32 between ranks)
            X = self.x_in[a].cuda().to(torch.int64)
            Xh, Xl = gd.limbs(X)
            pr.bnd[a - 1] = host_limbs(Xh, Xl)
            return X
        X = G.embed(self.M, self.toks.reshape(-1))
        for l in range(a):
            X = G.layer_forward_b(self.M, pr.M.layers[l] if not G.on_host(pr.M.layers[l])
                                  else G.layer_to(pr.M.layers[l], "cuda"), X, self.S)
        Xh, Xl = gd.limbs(X)
        pr.bnd[a - 1] = host_limbs(Xh, Xl)
        return X

    # ------------------------------------------------------------ prove pass
    def prove(self, Z, beta, seed):
        """Run the rank's forks.  Returns the fork results, the claims it made on the previous rank's
        top mix group, and (if its own top group waits for claims) nothing for M{b-1} yet.  The witness
        checks (model.check) are collected on the device and read once per fork, before its result is
        made (DEFER_WIT): a failing check raises before the fork's result exists, so nothing built on it
        leaves the rank."""
        with _wit_checks():
            return self._prove(Z, beta, seed)

    def _prove(self, Z, beta, seed):
        from .transcript import fork_from, ForkResult
        from .glmproof import HostWit, DEV_SESSION, bind_producers, fork_digest, producers
        from .llm import rm
        ctx, pr = self.ctx, self.pr
        t0 = time.time()
        ctx.mode = "prove"
        ctx.Z, ctx.beta = Z, beta
        res = {}

        def fork(label):
            ctx.tr.end_device()
            t = fork_from(seed, label, ctx.D)
            if label[:1] == b"M" or label == b"emb":          # its producer forks are this rank's, finished
                bind_producers(t, [(lb, fork_digest(res[lb])) for lb in producers(label, pr.L)])
            ctx.use_tr(t)
            if DEV_SESSION:
                t.begin_device()
            return t

        def result(t):
            _flush_wit()
            t.end_device()
            return ForkResult.of(t)
        if self.last:
            t = fork(b"fin")
            pr.fin_steps()
            ctx.open("fin", pr.fin_tensors())
            ctx.open("Wlm", pr.weight_tensors("Wlm"))
            res[b"fin"] = result(t)
        tl = time.time()
        own, L = set(self.layers), pr.L
        for l in reversed(self.layers):
            t = fork(b"L%d" % l)
            pr.set_wit(l, pr.layer_input(l))
            us = pr.layer_steps(l)
            for u in reversed(us[:-1]):
                u.open()
            for g in pr.wgroups(l):
                ctx.open(g, pr.weight_tensors(g))
            res[b"L%d" % l] = result(t)
            if l + 1 < L and l + 1 not in own:
                # a run's top layer: its last mix group waits for the claims of layer l + 1 (another rank's),
                # opened in open_top; an own copy (host tensors live in pools reset at the next layer)
                self.top_tensors[l] = {k: (v.cpu() if v.is_cuda else v.clone()) for k, v in us[-1].tensors().items()}
            else:
                t = fork(b"M%d" % l)
                us[-1].open()
                ctx.pcs.segment(l)                  # layer l's units are all opened
                ctx.pcs.flush_segments()
                res[b"M%d" % l] = result(t)
            tl = self.layer_time("prove", l, tl)
        pr.keep_wit()
        pr.wit = {}
        HostWit.clear_cache()
        if self.first:
            t = fork(b"emb")
            pr.emb_steps()
            ctx.open("emb.g", {"emb.Xh": rm(pr.emb_data()[0], self.cb)})
            ctx.open("emb", pr.weight_tensors("emb"))
            res[b"emb"] = result(t)
        # each run's first layer a claimed layer a - 1's last mix group (another rank's)
        foreign = {a - 1: self.take_claims(f"{a - 1}.f.mix") for a, b in self.runs if a > 0}
        return dict(forks=res, foreign=foreign, t=time.time() - t0, tm=dict(pr.tm.t))

    def take_claims(self, gname):
        """Remove and return (host values) the claims made on the tensors of group gname."""
        from .proto import _host as _h
        _host = lambda x: None if x is None else _h(x)          # the prover keeps no claimed values
        ctx = self.ctx
        out = {}
        for name, K, c in ctx.groups[gname]:
            cl = [(_host(pt), {b: _host(v) for b, v in vals.items()}) for pt, vals in ctx.claims.pop(name, [])]
            wc = [(_host(pt), {b: _host(w) for b, w in wb.items()}, _host(v)) for pt, wb, v in ctx.wclaims.pop(name, [])]
            out[name] = (cl, wc)
        return out

    def open_top(self, foreign, seed, prod):
        """Forks M{l} of the rank's runs' top layers l: open each top mix group with the claims layer
        l + 1's rank made (foreign[l]) before the rank's own; prod[l]: the final states of the forks
        that made those claims (glmproof.producers), bound before the opening's challenges."""
        from .transcript import fork_from, ForkResult
        from .glmproof import DEV_SESSION, bind_producers
        ctx = self.ctx
        out = {}
        for l in sorted(self.top_tensors, reverse=True):
            g = f"{l}.f.mix"
            for name, (cl, wc) in foreign[l].items():
                ctx.claims[name] = list(cl) + ctx.claims.get(name, [])
                ctx.wclaims[name] = list(wc) + ctx.wclaims.get(name, [])
            t = fork_from(seed, b"M%d" % l, ctx.D)
            bind_producers(t, prod[l])
            ctx.use_tr(t)
            if DEV_SESSION:
                t.begin_device()
            ctx.open(g, self.top_tensors.pop(l))           # host columns: gpcs.on_dev moves them
            ctx.pcs.segment(l)
            ctx.pcs.flush_segments()
            t.end_device()
            out[b"M%d" % l] = ForkResult.of(t)
        return out

    def export_ucs(self):
        """The P2 state of every (unit, class) the rank opened, on the host."""
        from .lazy import materialize, is_lazy
        from .fe import fe
        from .gpcs import DO
        F8 = fe(DO)
        pcs = self.ctx.pcs
        keys = [k for k in pcs.ucs if k[0] in set(self.groups)]
        ucs = [pcs.ucs[k] for k in keys]
        materialize([[uc.rho, uc.alpha, uc.y] for uc in ucs])
        out = {}
        for k, uc in zip(keys, ucs):
            for a in ("rho", "alpha", "y"):
                v = getattr(uc, a)
                if is_lazy(v):
                    setattr(uc, a, F8.c(v.np()) if a == "y" else v.np())
            out[k] = dict(rho=np.asarray(uc.rho), alpha=np.asarray(uc.alpha), y=uc.y,
                          v=None if uc.v is None else uc.v.cpu())
        # the rank's closed segments: one unit PU per (segment, class), its H_c stays here (P3, P4)
        segs = {}
        pus = [pu for seg in pcs.segs for pu in seg.pus]
        materialize([[pu.rho, pu.y] for pu in pus])
        for seg in pcs.segs:
            i = pcs.seg_of[seg.names[0]]
            for pu in seg.pus:
                for a in ("rho", "y"):
                    v = getattr(pu, a)
                    if is_lazy(v):
                        setattr(pu, a, F8.c(v.np()) if a == "y" else v.np())
            segs[i] = [(pu.c, np.asarray(pu.rho), pu.y, None if pu.v is None else pu.v.cpu()) for pu in seg.pus]
        return dict(ucs=out, segs=segs)

    # ------------------------------------------------------------ PCS opening passes
    # ---- units the coordinator opened but this rank reads in P3-P5: its own LogUp multiplicity units
    # mult{off + j}, and the table unit (rank 0)
    def set_mult_off(self, off):
        self.moff = off

    def _mults(self):
        return [f"mult{self.moff + j}" for j in range(len(self.mstore))]

    def _foreign_provider(self, skip=None):
        from . import logup
        ch = logup.Chunks(logup.GLM_LIMIT)
        ch.store = self.mstore
        for j, nm in enumerate(self._mults()):
            if not skip or nm not in skip:
                yield nm, {nm: ch.get(j)}
        if self.coord and (not skip or "tab" not in skip):
            yield "tab", self.pr.tab_tensors()

    def _foreign(self):
        return self._mults() + (["tab"] if self.coord else [])

    def _set_foreign(self, finfo):
        """The coordinator's opening of the foreign units: alpha per class, caps per tree."""
        from . import tables as tb
        from .gpcs import UC
        pcs = self.ctx.pcs
        for nm, (alphas, caps) in finfo.items():
            if nm not in pcs.units:
                pcs.declare(nm, [(nm, 1, tb.LOG_ROWS)])
            for c, a in alphas.items():
                pcs.ucs[(nm, c)] = UC(pcs.units[nm], c, None, a, None)
            pcs.caps.update(caps)

    def _pus(self):
        pcs = self.ctx.pcs
        return {(pcs.seg_of[seg.names[0]], pu.c): pu for seg in pcs.segs for pu in seg.pus}

    def p3(self, r, mc, NV, finfo):
        pcs = self.ctx.pcs
        self._set_foreign(finfo)
        pus = self._pus()
        pcs.p3_pass(self.provider, r, mc, NV, list(pus.values()))
        pcs.p3_pass(self._foreign_provider, r, mc, NV, [])
        own = (set(self.groups) | set(self._foreign())) - set(pcs.seg_of)
        out = {}
        for k, uc in pcs.ucs.items():
            if k[0] in own and uc.w is not None:
                out[k] = uc.w.cpu()
                uc.w = None
        for k, pu in pus.items():
            out[("seg",) + k] = pu.w.cpu()
            pu.w = None
        return out

    def p4(self, scs, classes):
        from .ext import gops
        from .gpcs import DO
        pcs = self.ctx.pcs
        G8 = gops(DO)
        pus = self._pus()
        for k, sc in scs.items():
            if k[0] == "seg":
                pus[k[1:]].sc = sc
            else:
                pcs.ucs[k].sc = sc
        H = pcs.p4_pass(self.provider, classes, list(pus.values()))
        Hf = pcs.p4_pass(self._foreign_provider, classes, [])
        return {c: G8.add(H[c], Hf[c]).cpu() for c in classes}

    def p5(self, qs, NV, last):
        import torch
        pcs = self.ctx.pcs
        log = os.environ.get("ZK_PCSLOG")
        t0 = time.time()
        tw = {}                              # weights / activations: [seconds producing the tensors, bytes]
        wg = set(self.pr.wgroups())

        def timed(skip=None):
            it = self.provider(skip)
            while True:
                torch.cuda.synchronize()
                ts = time.time()
                x = next(it, None)
                if x is None:
                    return
                torch.cuda.synchronize()
                a = tw.setdefault("weights" if x[0] in wg else "activations", [0.0, 0])
                a[0] += time.time() - ts
                a[1] += sum(v.numel() * v.element_size() for v in x[1].values() if torch.is_tensor(v))
                yield x
        out, tout = pcs.p5_pass(timed if log else self.provider, qs, NV, last)
        from .gpcs import noncanon_check
        noncanon_check()
        t1 = time.time()
        o2, t2 = pcs.p5_pass(self._foreign_provider, qs, NV, last)
        if log:
            torch.cuda.synchronize()
            own = [g for g in self.groups if g in pcs.units]
            hit = sum(all(t in pcs.kept for t in pcs._set_trees(pcs._sid(g))) for g in own)
            tens = ", ".join(f"{k} {t:.1f}s {b / 2**30:.1f} GiB" for k, (t, b) in tw.items())
            print(f"[pcs] rank {self.rank} P5: groups {t1 - t0:.1f}s (their tensors: {tens}; {hit}/{len(own)} "
                  f"with stored trees), multiplicities + table {time.time() - t1:.1f}s", flush=True)
        out.update(o2)
        tout.update(t2)
        from . import gpcs
        pcs.kept = {}                        # the rank's stored trees and g_t buffers (finish releases the coordinator's)
        gpcs._POOL.release()
        return out, tout


def cal_dir(spec):
    """Cache directory of the calibration of a real-model spec: model, calibration tokens (T), layers and
    the quantization code (glm_model.py, glm_ref.py) decide it."""
    import hashlib
    from . import glm_model as G, glm_ref as R
    h = hashlib.sha1()
    for mod in (G, R):
        with open(mod.__file__, "rb") as f:
            h.update(f.read())
    h.update(repr((spec["L"], spec["T"], 15, 1234)).encode())
    root = os.environ.get("ZK_CAL_DIR", os.path.expanduser("~/.cache/sable/glm_cal"))
    return os.path.join(root, h.hexdigest()[:16])


def _differs(a, b):
    import torch
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)) or a.shape != b.shape or a.dtype != b.dtype:
            return True
        if a.device.type == "meta" or b.device.type == "meta":
            return False
        return not torch.equal(a.cpu(), b.cpu())
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) != len(b) or any(_differs(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() != b.keys() or any(_differs(a[k], b[k]) for k in a)
    try:
        return bool(a != b)
    except Exception:                       # noqa: BLE001
        return True


def _to_cpu(x):
    import torch
    if torch.is_tensor(x):
        return x.cpu()
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(v) for v in x)
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    return x


def build_model(spec):
    """(M, tokens (cuda), targets (cuda), cb) for a bench spec; every rank builds the same model."""
    import torch
    from . import glm_ref as R
    from . import glm_model as G
    if spec["kind"] == "tiny":
        T, ngen, B = spec["T"], spec["ngen"], int(spec.get("B", 1))
        cfg = R.tiny_cfg()
        get = R.random_get(cfg, seed=0, device="cuda")
        toks = torch.randint(0, cfg.V, (T,), generator=torch.Generator().manual_seed(3))
        M = G.quantize(cfg, get, toks.cuda(), dev="cuda", f_h=17)
        if "prompt_seed" in spec:         # the same model (calibrated on the default tokens), another prompt
            toks = torch.randint(0, cfg.V, (T,), generator=torch.Generator().manual_seed(spec["prompt_seed"]))
        if "prompt_const" in spec:        # (tests) a constant prompt: duplicate key tiles, equal columns
            toks = torch.full((T,), int(spec["prompt_const"]), dtype=torch.int64)
        if B > 1:                         # sequence 0 the default prompt, the others from seeds 100 + b
            toks = torch.stack([toks] + [torch.randint(0, cfg.V, (T,), generator=torch.Generator().manual_seed(100 + b))
                                         for b in range(1, B)])
        toks = toks.cuda()
        if B == 1:
            targets = G.forward(M, toks)[T - ngen:].argmax(dim=1)
        else:
            targets = torch.stack([G.forward(M, toks[b])[T - ngen:].argmax(dim=1) for b in range(B)])
        return M, toks, targets, 7
    raise NotImplementedError(spec["kind"])


# =================================================================== processes
# Witness checks of the commit and prove passes (glm_model / gadgets / glm model.check calls) are device
# booleans read once per layer (commit) or fork (prove) instead of one host sync each.  ZK_DEFER_WIT=0:
# each check synchronizes where it is made.  The checks never change a witness value.
DEFER_WIT = os.environ.get("ZK_DEFER_WIT", "1") != "0"


def _wit_checks():
    import contextlib
    from . import model as mdl
    return mdl.deferred_checks() if DEFER_WIT else contextlib.nullcontext()


def _flush_wit():
    from . import model as mdl
    mdl.flush_checks()


def _layer_seqs_or_fail(M, Ly, Xs, layer):
    """glm_model.layer_forward_seqs on the sequences still alive; when F_O's range checks fail on the
    batch, the layer runs one sequence at a time and a failing sequence becomes ("fail", layer, message)
    (an input outside F_O's ranges: the prover could not prove it either), passed on to the scores."""
    from . import glm_model as G
    live = [k for k, X in enumerate(Xs) if not isinstance(X, tuple)]
    out = list(Xs)
    if not live:
        return out
    try:
        for k, Y in zip(live, G.layer_forward_seqs(M, Ly, [Xs[k] for k in live])):
            out[k] = Y
    except AssertionError:
        for k in live:
            try:
                out[k] = G.layer_forward(M, Ly, Xs[k])
            except AssertionError as e:
                out[k] = ("fail", layer, str(e))
    return out


def fwd_chunk_rows(S, B=1):
    """ZK_FWD_CHUNK=<rows>: the forward pass pipelined over chunks of that many rows of each sequence (0 or >= S: the
    whole-sequence pass).  A multiple of the KDA recurrence chunk (128 rows; also of the MLA pool).  Unset: 2048 rows
    above 4096 rows and 1024 at 4096 rows per sequence (measured: 16K forward ~150 -> ~57 s, 1 x 4K
    52 -> 45 s; proofs byte-identical)."""
    from . import glm_model as G
    ev = os.environ.get("ZK_FWD_CHUNK")
    Tc = int(ev or 0) if ev is not None else (2048 if S > 4096 else 1024 if S == 4096 else 0)
    if Tc <= 0 or Tc >= S:
        return 0
    if Tc % G.KDA_C:
        raise ValueError(f"ZK_FWD_CHUNK={Tc}: not a multiple of {G.KDA_C} rows")
    return Tc


def fwd_pipeline(pool, lruns, X, B, S, Tc, mark=None):
    """The forward pass over chunks of Tc rows of each sequence, pipelined across ranks: task (run i, chunk c)
    (Rank.forward_chunk) runs once (i - 1, c) is done (its input) and after (i, c - 1) (the same rank, in
    order); a rank with several ready tasks takes the deepest run first.  The chunks pass through this
    process (int32 on the host), as forward()'s streams.  X: the embedded tokens (B S rows, b-major).
    Returns the last run's output (B S rows, int32), as the whole-sequence pass."""
    import torch
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    bounds = [(c0, min(S, c0 + Tc)) for c0 in range(0, S, Tc)]
    nr, nc = len(lruns), len(bounds)
    sh = tuple(X.shape[1:])
    Xv = X.view(B, S, *sh)
    inp = {(0, c): Xv[:, c0:c1].reshape(B * (c1 - c0), *sh) for c, (c0, c1) in enumerate(bounds)}
    out = None
    nxt = [0] * nr                                    # each run's next chunk to dispatch
    ranks = sorted({r for a, b, r in lruns})
    running = {}                                      # future -> (run, chunk)
    busy = set()
    ndone = 0
    ex = ThreadPoolExecutor(len(ranks))
    try:
        while ndone < nr * nc:
            for r in ranks:
                if r in busy:
                    continue
                ready = [i for i in range(nr) if lruns[i][2] == r and nxt[i] < nc and (i, nxt[i]) in inp]
                if not ready:
                    continue
                i = max(ready)                        # the deepest run: drains the pipeline
                c = nxt[i]
                a, b, _ = lruns[i]
                c0, c1 = bounds[c]
                running[ex.submit(pool.one, r, "forward_chunk", inp.pop((i, c)), a, b, c0, c1, c == nc - 1)] = (i, c)
                nxt[i] += 1
                busy.add(r)
            assert running, "forward pipeline: no task ready"
            done, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for f in done:
                i, c = running.pop(f)
                busy.discard(lruns[i][2])
                Y = f.result()
                ndone += 1
                if i + 1 < nr:
                    inp[(i + 1, c)] = Y
                else:
                    if out is None:
                        out = torch.empty((B * S,) + tuple(Y.shape[1:]), dtype=Y.dtype)
                    c0, c1 = bounds[c]
                    out.view(B, S, *Y.shape[1:])[:, c0:c1] = Y.view(B, c1 - c0, *Y.shape[1:])
                if mark is not None and c == nc - 1:
                    mark(f"forward layers {lruns[i][0]}-{lruns[i][1] - 1} (rank {lruns[i][2]}), {nc} chunks")
    finally:
        ex.shutdown(wait=True)
    return out


def _wait(ev, what, limit=7200):
    """ev.wait with a deadline (a commit thread waiting on a forward pass that failed must not hang)."""
    if not ev.wait(limit):
        raise RuntimeError(f"timed out waiting for {what}")


def _stacks_on_usr1():
    """kill -USR1 <pid> prints every thread's Python stack to stderr (the run's log): a hung or slow rank can be
    inspected without a debugger's privileges."""
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)


def _rank_main(rank, gpu, nw, spec, conn):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    _stacks_on_usr1()
    try:
        rk = Rank(rank, nw, spec)
        conn.send(("ok", None))
    except Exception:                       # noqa: BLE001
        conn.send(("err", traceback.format_exc()))
        return
    while True:
        meth, args = conn.recv()
        if meth == "stop":
            return
        try:
            conn.send(("ok", getattr(rk, meth)(*args)))
        except Exception:                   # noqa: BLE001
            conn.send(("err", traceback.format_exc()))


class Pool:
    """Ranks 1 .. nw-1 in processes (one card each); rank 0 runs in this process."""

    def __init__(self, nw, spec, gpus):
        import torch.multiprocessing as mp
        self.nw = nw
        ctxm = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for r in range(1, nw):
            a, b = ctxm.Pipe()
            p = ctxm.Process(target=_rank_main, args=(r, gpus[r], nw, spec, b), daemon=True)
            p.start()
            b.close()                   # the child's end: a rank that dies then reads as EOF here, not a hang
            self.conns.append(a)
            self.procs.append(p)
        _stacks_on_usr1()
        self.local = Rank(0, nw, spec)
        for c in self.conns:
            self._get(c)

    def _dead(self, c):
        p = self.procs[self.conns.index(c)]
        p.join(timeout=5)
        return RuntimeError(f"rank {self.conns.index(c) + 1} exited without a reply (exit code {p.exitcode})")

    def _get(self, c):
        try:
            st, v = c.recv()
        except (EOFError, ConnectionResetError, BrokenPipeError):
            raise self._dead(c) from None
        if st != "ok":
            raise RuntimeError("rank failed:\n" + v)
        return v

    def _collect(self, ranks):
        """Receive the replies of ranks (>= 1) on a thread, in the order they finish: a reply larger than
        the pipe's buffer (a rank's forks) is only sent while it is read, so reading them one by one at the
        end serializes the transfers behind the slowest rank.  Returns a function giving {rank: reply}."""
        import pickle
        import queue
        import threading
        from multiprocessing.connection import wait
        q = queue.Queue()

        def run():
            # bytes only (the reads release the GIL); join unpickles them, each as soon as the caller is free
            pend = {self.conns[r - 1]: r for r in ranks}
            try:
                while pend:
                    for c in wait(list(pend)):
                        try:
                            b = c.recv_bytes()
                        except (EOFError, ConnectionResetError, BrokenPipeError):
                            raise self._dead(c) from None
                        q.put((pend.pop(c), b))
            except BaseException as e:      # noqa: BLE001 (raised in the caller)
                q.put((None, e))
        th = threading.Thread(target=run, daemon=True)
        th.start()

        def join():
            res = {}
            while len(res) < len(ranks):
                r, b = q.get()
                if r is None:
                    raise b
                st, v = pickle.loads(b)
                if st != "ok":
                    raise RuntimeError("rank failed:\n" + v)
                res[r] = v
            th.join()
            return res
        return join

    def call(self, meth, args_by_rank):
        """meth on every rank (args_by_rank[r]: tuple or None to skip), in parallel."""
        return self.call_then(meth, args_by_rank, None)[0]

    def all(self, meth, *args):
        return self.call(meth, [args] * self.nw)

    def call_then(self, meth, args_by_rank, fn):
        """call(meth, args_by_rank), running fn() (if any) in this process after rank 0's call, while the
        other ranks' replies are received.  Returns (results, fn())."""
        ranks = [r for r in range(1, self.nw) if args_by_rank[r] is not None]
        for r in ranks:
            try:
                self.conns[r - 1].send((meth, args_by_rank[r]))
            except (BrokenPipeError, ConnectionResetError):
                raise self._dead(self.conns[r - 1]) from None
        join = self._collect(ranks)
        out = [None] * self.nw
        if args_by_rank[0] is not None:
            out[0] = getattr(self.local, meth)(*args_by_rank[0])
        extra = fn() if fn is not None else None
        for r, v in join().items():
            out[r] = v
        return out, extra

    def one(self, r, meth, *args):
        return self.call(meth, [args if i == r else None for i in range(self.nw)])[r]

    def close(self):
        for c in self.conns:
            try:
                c.send(("stop", ()))
            except Exception:               # noqa: BLE001
                pass
        for p in self.procs:
            p.join(timeout=30)


# =================================================================== the coordinator
def prove(spec, nw, gpus=None, log=print, pool=None, toks=None):
    """Distributed proof of the bench spec on nw cards; returns (proof dict, times).  pool: a kept Pool
    (MainProver: built, calibration loaded and light layers exchanged once; then not closed here); toks: this
    proof's tokens (default: the spec's)."""
    import torch
    from . import tables as tb
    from . import logup
    from .proto import Ctx
    from .transcript import Transcript
    from .gpcs import UC, DO
    from .ext import gops
    gpus = gpus or list(range(nw))
    tm = {}

    def mark(what):
        """ZK_LAYERT=1: a timestamped coordinator step (timeline of where the cards wait)."""
        if os.environ.get("ZK_LAYERT") == "1":
            log(f"[mark] {what} at {time.time():.1f}")
    t0 = time.time()
    keep = pool is not None
    if pool is None:
        pool = Pool(nw, spec, gpus)
    tm["build"] = time.time() - t0
    owner = {}                               # layer -> rank (layer_assignment)
    for r, ls in enumerate(pool.all("owned_layers")):
        owner.update({l: r for l in ls})
    L_ = len(owner)
    lruns = sorted((a, b, owner[a]) for r in range(nw) for a, b in runs_of(sorted(l for l in owner if owner[l] == r)))
    log(f"[dist] layers per rank: {[[(a, b) for a, b, r_ in lruns if r_ == r] for r in range(nw)]}")
    vmodel = None
    # the commit pass overlapped with the forward pass (Rank.commit_start); the same proof bytes (checked at 4K and
    # 16K).  On by default up to 4096 rows (1 x 4K: -18 s); off above, where a rank's committed trees and its
    # later forward pass do not fit on one card together (16K ran out of memory).  ZK_COMMIT_OVERLAP=0/1 forces it.
    ov = os.environ.get("ZK_COMMIT_OVERLAP")
    rows = int(spec.get("B", 1)) * int(spec.get("T", 0))
    # ZK_COMMIT_OVERLAP=last (the default above 4096 rows): each rank starts its commit pass once its last run's
    # forward is done, so its trees never share the card with a forward pass of its own.
    overlap = spec["kind"] != "tiny" and (ov in ("1", "last") if ov in ("0", "1", "last") else True)
    defer = overlap and (ov == "last" or (ov is None and rows > 4096))
    try:
        if spec["kind"] != "tiny":
            # calibration and the forward pass of the proof tokens, rank by rank
            t = time.time()
            import torch
            af = os.path.join(cal_dir(spec), "attrs.pt")
            cached = [None] if getattr(pool, "cal", None) is not None else \
                (pool.all("load_cal") if os.path.exists(af) else [None])
            if getattr(pool, "cal", None) is not None:   # a kept pool: calibrated and its light layers exchanged
                cal, attrs, light = pool.cal, pool.attrs, pool.light
            elif all(c_ is not None for c_ in cached):
                cal, attrs = {}, torch.load(af, weights_only=False)
                for c_ in cached:
                    cal.update(c_)
                log(f"[dist] calibration from {cal_dir(spec)}")
            else:
                Xc, cal, attrs = pool.local.calib_input(), {}, {}
                for a, b, r in lruns:                   # every run of layers, in layer order
                    Xc, c_, attrs = pool.one(r, "calibrate", Xc, attrs, a, b)
                    cal.update(c_)
                pool.call("save_cal", [(cal,)] * nw)
                torch.save(attrs, af + ".tmp")
                os.replace(af + ".tmp", af)
                log(f"[dist] calibration {time.time() - t:.1f}s, saved to {cal_dir(spec)}")
            mark("calibration loaded")
            if getattr(pool, "cal", None) is None:
                pool.all("set_attrs", attrs)
                light = {}
                for d in pool.all("light"):
                    light.update(d)
                if keep:
                    pool.cal, pool.attrs, pool.light = cal, attrs, light
            mark("light layers exchanged")
            if toks is not None:
                pool.all("set_tokens", toks.cpu())
            if overlap:                                 # every rank commits each run once its forward is done
                pool.all("finalize", cal, light, attrs, None)
                pool.all("commit_start", defer)
                mark("finalized, commit threads started")
            X = pool.local.embed_tokens()
            Tc = fwd_chunk_rows(int(spec["T"]), int(spec.get("B", 1)))
            if Tc:                                      # ZK_FWD_CHUNK: pipelined over chunks (same streams)
                log(f"[dist] forward pass pipelined over chunks of {Tc} rows")
                X = fwd_pipeline(pool, lruns, X, int(spec.get("B", 1)), int(spec["T"]), Tc, mark)
            else:
                for a, b, r in lruns:
                    X = pool.one(r, "forward", X, a, b)
                    mark(f"forward layers {a}-{b - 1} (rank {r})")
            targets = pool.one(owner[L_ - 1], "head", X, spec["ngen"])
            if overlap:
                pool.all("set_targets", targets)
            else:
                pool.all("finalize", cal, light, attrs, targets)
            mark("finalized")
            sc = {}
            for d in pool.all("scalars"):
                sc.update(d)
            vmodel = dict(cal=cal, light=light, scalars=sc, toks=pool.local.toks.cpu(), targets=targets)
            tm["calib+forward"] = time.time() - t
            log(f"[dist] calibration + forward {tm['calib+forward']:.1f}s")
        tm["setup"] = time.time() - t0
        rk0 = pool.local
        pr, M = rk0.pr, rk0.M
        from .glmproof import GLMProof, statement, _digest
        stmt = statement(M, rk0.toks, rk0.targets, rk0.cb, vmodel["scalars"] if vmodel is not None else None)
        tr = Transcript(stmt, 4)
        ctx = Ctx("commit", tr, 4)
        cpr = GLMProof(ctx, M, rk0.gt, rk0.toks, rk0.targets, cb=rk0.cb)
        cpr.declare()
        cpr.send_layout()
        # ---- commit pass on every rank
        t = time.time()
        com = pool.all("commit_join" if overlap else "commit")
        tm["commit"] = time.time() - t
        log(f"[dist] commit {tm['commit']:.1f}s per rank {[round(c['t'], 1) for c in com]}")
        log(f"[dist] MoE slot shift: max {max(c['moe_shift_max'] for c in com)} (provable up to {tb.SR_KMAX})")
        for r in range(nw):
            for a, d in com[r]["b_in"].items():
                d2 = com[owner[a - 1]]["b_out"][a - 1]
                if d != d2:
                    raise RuntimeError(f"layer {a}'s input streams (rank {r}) differ from layer {a - 1}'s committed "
                                       f"output (rank {owner[a - 1]}) ({d} vs {d2}): the proof would not verify")
        caps = {}
        for c in com:
            caps.update(c["caps"])
        for g in cpr.wgroups():
            ctx.pcs.commit_caps(g, caps[g])
        C_W = _digest(ctx, cpr.wgroups())          # the weight commitment the verifier must expect
        if vmodel is not None:
            vmodel["C_W"] = C_W
        # the fixed table unit (the coordinator's; caps cached per model, as GLMProof.run)
        tc = M.__dict__.setdefault("_tab_cache", {})
        tkey = ("tab", tb.LOG_ROWS, tuple(sorted(getattr(ctx, "pcs_args", {}).items())))
        if tkey in tc:
            ctx.pcs.commit_caps("tab", tc[tkey][1])
        else:
            ctx.commit("tab", cpr.tab_tensors())
            tc[tkey] = (None, ctx.pcs.cap_bytes("tab"))
        for g in ["emb.g"] + [g for l in range(cpr.L) for g in cpr.groups(l)] + ["fin"]:
            ctx.pcs.commit_caps(g, caps[g])
        # merged LogUp chunks
        ch = logup.Chunks(logup.GLM_LIMIT)
        moffs = []
        for c in com:
            off = len(ch.store)
            moffs.append((off, len(c["store"])))
            ch.store += c["store"]
            for k, i in c["assign"].items():
                ch.assign[k] = i + off
        ctx.chunks = ch
        pool.call("set_mult_off", [(o,) for o, _ in moffs])
        log(f"[dist] {ch.n()} LogUp chunks")
        mark("chunks merged")
        tr.send_bytes(ch.assign_bytes())
        mcaps = [c_ for c in com for c_ in c["mcaps"]]      # committed by the ranks, in the merged order
        assert len(mcaps) == ch.n()
        for i in range(ch.n()):
            ctx.group(f"mult{i}", [(f"mult{i}", 1, tb.LOG_ROWS)])
            ctx.pcs.commit_caps(f"mult{i}", mcaps[i])
        from .glmproof import GRIND_LOOKUP
        from . import gkr
        mark("multiplicity units committed")
        tr.grind_bytes(GRIND_LOOKUP)
        mark("grind")
        ctx.mode = "prove"
        ctx.Z, ctx.beta = ctx.chal(), ctx.chal(gkr.NBETA)
        Zh, bh = np.asarray(ctx.Z), np.asarray(ctx.beta)
        seed = tr.seed()
        ttab = tr.fork(b"tab")                      # forked at the ranks' seed

        def tab_fork():
            """Fork tab (glmproof.run): the table side and the openings of the table and multiplicity units,
            on this card once rank 0's forks are done, while the other ranks finish theirs.  Returns the
            opening states it made (put after the ranks' ones, in the single-card prover's order)."""
            from .glmproof import DEV_SESSION
            pcs = ctx.pcs
            n0 = set(pcs.ucs)
            ctx.use_tr(ttab)
            if DEV_SESSION:
                ttab.begin_device()
            tcols = rk0.gt.columns("cuda")
            logup.table_side(ctx, tcols, ch, None, None)
            ctx.open("tab", {f"tab{j}": c_ for j, c_ in enumerate(tcols)})
            del tcols
            for i in range(ch.n()):
                ctx.open(f"mult{i}", {f"mult{i}": ch.get(i)})
            ttab.end_device()
            ctx.use_tr(tr)
            mark("tab fork")
            return {k: pcs.ucs.pop(k) for k in list(pcs.ucs) if k not in n0}
        # ---- prove pass: every rank's forks (and fork tab); then the deferred top mix groups
        t = time.time()
        pv, tab_ucs = pool.call_then("prove", [(Zh, bh, seed)] * nw, tab_fork)
        mark("ranks' prove passes returned")
        forks = {}
        for p in pv:
            forks.update(p["forks"])
        fgn = [{} for _ in range(nw)]           # claims on a run's top mix group, to that layer's rank
        for p in pv:
            for l, cl in p["foreign"].items():
                fgn[owner[l]][l] = cl
        from .glmproof import fork_digest, producers
        prod = [{l: [(lb, fork_digest(forks[lb])) for lb in producers(b"M%d" % l, cpr.L)] for l in fgn[r]}
                for r in range(nw)]
        tops = pool.call("open_top", [(fgn[r], seed, prod[r]) if fgn[r] else None for r in range(nw)])
        for o in tops:
            if o:
                forks.update(o)
        mark("open_top")
        tm["prove"] = time.time() - t
        log(f"[dist] prove {tm['prove']:.1f}s per rank {[round(p['t'], 1) for p in pv]}")
        phases = {}
        for p in pv:
            for k, v in p["tm"].items():
                phases[k] = phases.get(k, 0.0) + v
        log(f"[dist] phases summed over ranks (commit + prove): {({k: round(v, 1) for k, v in sorted(phases.items())})}")
        labels = [b"fin"] + [x for l in range(cpr.L - 1, -1, -1) for x in (b"L%d" % l, b"M%d" % l)] + [b"emb"]
        for lb in labels:
            tr.add_fork(lb, forks[lb])
        labels.append(b"tab")
        tr.join(labels)
        # ---- table side and the PCS opening
        t = time.time()
        from .gpcs import SEG, PU
        pcs = ctx.pcs
        owner, segs = {}, {}
        exs = pool.all("export_ucs")
        mark("export_ucs")
        for r, ex in enumerate(exs):
            for (g, c), d in ex["ucs"].items():
                uc = UC(pcs.units[g], c, d["rho"], d["alpha"], d["y"], None if d["v"] is None else d["v"].cuda())
                pcs.ucs[(g, c)] = uc
                owner[g] = r
            for i, pl in ex["segs"].items():
                segs[i] = (r, pl)
        # the segments in the single-card proof's order (closed at the end of forks M{L-1} .. M{0})
        seg_owner = {}
        for i in range(len(pcs.seg_decl) - 1, -1, -1):
            r, pl = segs[i]
            names = pcs.seg_decl[i]
            seg = SEG(names, [(n, c) for n in names for c in pcs.units[n].cls])
            for c, rho, y, v in pl:
                pu = PU(seg, c, rho, y, None if v is None else v.cuda())
                pu.key = (i, c)
                seg.pus.append(pu)
                seg_owner[(i, c)] = r
            pcs.segs.append(seg)
        for r, (o, n) in enumerate(moffs):          # each rank reads the multiplicity units it made
            for i in range(o, o + n):
                owner[f"mult{i}"] = r
        owner["tab"] = 0
        pcs.ucs.update(tab_ucs)
        mark("segments rebuilt")
        G8 = gops(DO)

        def finfo(r):
            """The units the coordinator opened that rank r reads: alpha per class, caps per tree."""
            names = [f"mult{i}" for i in range(*((moffs[r][0], moffs[r][0] + moffs[r][1])))] + (["tab"] if r == 0 else [])
            out = {}
            for nm in names:
                al = {c: np.asarray(pcs.ucs[(nm, c)].alpha) for c in pcs.units[nm].cls}
                cp = {tid: pcs.caps[tid] for tid in pcs._set_trees(pcs._sid(nm))}
                out[nm] = (al, cp)
            return out
        pu_of = {pu.key: pu for seg in pcs.segs for pu in seg.pus}

        def p3(provider, r_, mc, NV, pus):
            mark("P3 start")
            for ws in pool.call("p3", [(r_, mc, NV, finfo(r)) for r in range(nw)]):
                for k, w in ws.items():
                    if k[0] == "seg":
                        pu_of[k[1:]].w = w.cuda()
                    else:
                        pcs.ucs[k].w = w.cuda()
            mark("P3 done")

        def p4(provider, classes, pus):
            mark("P4 start")
            H = {c: G8.zeros(1 << c) for c in classes}
            args = []
            for r in range(nw):
                sc = {k: pcs.ucs[k].sc for k in pcs.ucs
                      if owner.get(k[0]) == r and k[0] not in pcs.seg_of and getattr(pcs.ucs[k], "sc", None) is not None}
                sc.update({("seg",) + k: pu.sc for k, pu in pu_of.items() if seg_owner[k] == r})
                args.append((sc, classes))
            for Hr in pool.call("p4", args):
                for c, h in Hr.items():
                    H[c] = G8.add(H[c], h.cuda())
            mark("P4 done")
            return H

        def p5(provider, qs, NV, last):
            mark("P5 start")
            out, tout = {}, {}
            for o, t_ in pool.all("p5", qs, NV, last):
                out.update(o)
                tout.update(t_)
            mark("P5 done")
            return out, tout
        pcs.p3_pass, pcs.p4_pass, pcs.p5_pass = p3, p4, p5
        ctx.finish(lambda skip=None: iter(()))
        mark("finish")
        tm["pcs"] = time.time() - t
        log(f"[dist] table + pcs {tm['pcs']:.1f}s")
        tm["total"] = time.time() - t0
        return tr.proof(), tr.total_bytes(), tm, vmodel
    finally:
        if not keep:
            pool.close()


def verify(spec, proof, tamper=False, vmodel=None, release=None, release_digest=None):
    """Single-card verifier of a (distributed) proof (tamper: with the last target changed).
    Real model: the model comes from a release (glmrelease: path or loaded dict; release_digest its
    expected SHA-256), which a deployed verifier takes from the model publisher, never from the prover;
    vmodel then only supplies the statement's tokens and claimed targets.  Tiny model (no release): the
    verifier builds the model, C_W included."""
    import torch
    from . import glm_ref as R
    from . import glm_model as G
    from . import gtables as gt
    from . import glmrelease
    from .glmproof import GLMProof, statement
    from .proto import Ctx
    from .transcript import Transcript
    if release is None and spec["kind"] == "real":
        raise ValueError("the real model's verifier needs a model release (glmrelease)")
    if release is None:
        M, toks, targets, cb = build_model(spec)
        C_W = None
    else:
        rel = glmrelease.load(release, release_digest) if isinstance(release, str) else release
        if rel["kind"] != spec["kind"]:
            raise ValueError(f"model release for {rel['kind']!r}, proof spec {spec['kind']!r}")
        M = G.GModel(glmrelease.config(rel))
        M.cal.e.update({k: (v.cuda() if hasattr(v, "is_cuda") else v) for k, v in rel["cal"].items()})
        for k, v in rel["scalars"].items():
            setattr(M, k, v)
        M.layers = [G.layer_to(rel["light"][p], "cuda") for p in rel["layers"]]
        C_W = rel["C_W"]
        toks, targets, cb = vmodel["toks"].cuda(), vmodel["targets"].cuda(), rel["cb"]
    if tamper:
        targets = targets.clone()
        targets[-1] = (targets[-1] + 1) % M.cfg.V
    tg = gt.GTab(M)
    tg.use()
    tr = Transcript(statement(M, toks, targets, cb), 4, msgs=proof)
    return GLMProof(Ctx("verify", tr, 4), M, tg, toks, targets, cb=cb, C_W=C_W).run()
