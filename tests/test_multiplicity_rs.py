from types import SimpleNamespace

import numpy as np
import pytest
import torch

from zk import ext, gpcs, llm, logup, proofio, rs, tables
from zk.field import Ext, P
from zk.poly import Poly
from zk.proto import Ctx
from zk.transcript import Transcript


def test_exp_chunk_writers(monkeypatch):
    # Real take()/count()/group(), with a small host histogram in place of the GPU counters.
    monkeypatch.setattr(ext, "CPU", [True])
    ctx = Ctx("commit", None)
    chunks = ctx.chunks = logup.Chunks(limit=2)
    monkeypatch.setattr(tables, "LOG_ROWS", 4)
    monkeypatch.setattr(tables, "_DEV", ())
    monkeypatch.setattr(tables, "_count_group", lambda *args: None)
    monkeypatch.setattr(chunks, "_close", lambda: chunks.store.append(None) if chunks.cur is not None else None)
    exp = Poly.const(tables.EXP)
    col = SimpleNamespace(data=torch.zeros(1), kind=0, c=0, shared=False)
    tags = [exp, exp, exp, Poly.var(0)]
    dom = SimpleNamespace(name="test", n=0, K=1, lookups=[(t, [exp], None) for t in tags],
                          dyn=[False] * len(tags), cols=[col])
    tables.count(dom, chunks, lambda *args, **kwargs: None)
    chunks.take(("hist", 0), 2, exp_only=True)
    chunks.take(("other", 0), 1)
    chunks.take(("hist", 1), 1, exp_only=True)
    assert chunks.exp_only == [True, False, True, False]

    # Restore the real Qwen table dimensions; the support straddles columns 4 and 5.
    monkeypatch.setattr(tables, "LOG_ROWS", tables.LAYOUT.log_rows)
    monkeypatch.setenv("ZK_EXP_SPARSE_RS", "1")
    proto = SimpleNamespace(ctx=ctx)
    llm.Proto.declare_mult(proto, 4)
    assert [u.encode_span for u in ctx.pcs.units.values()] == [(4, 6), None, (4, 6), None]
    monkeypatch.setenv("ZK_EXP_SPARSE_RS", "0")
    ctx.pcs = gpcs.GPCS(None, True)
    llm.Proto.declare_mult(proto, 4)
    assert all(u.encode_span is None for u in ctx.pcs.units.values())


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize(("span", "expected_calls"), [((3, 5), [1, 1]), ((2, 6), [2, 2])])
def test_rs_batches_against_reference(monkeypatch, selected, span, expected_calls):
    c, ncols = 6, 9
    msg = np.zeros((ncols, 1 << c), dtype=np.int32)
    active = msg[slice(*span)]
    active[:] = np.random.default_rng(42).integers(0, P, size=active.shape)
    expected = torch.from_numpy(rs.encode_ref(msg, c + 1).astype(np.int32))
    calls = []

    def reference(cols, c, pos=None, *, out=None):
        calls.append(len(cols))
        cw = torch.from_numpy(rs.encode_ref(torch.stack(cols).numpy(), c + 1).astype(np.int32))
        return cw if out is None else out.copy_(cw)

    monkeypatch.setattr(gpcs, "encode_cols", reference)
    monkeypatch.setattr(gpcs, "_dev", lambda: "cpu")
    monkeypatch.setattr(gpcs, "CHUNK", 2)  # all-zero batches on both sides, active span crosses a batch
    pos = torch.tensor([125, 3, 0, 3, 64]) if selected else None
    actual = torch.cat(list(gpcs.encoded_batches(torch.from_numpy(msg).unbind(), c, pos, span)))
    assert calls == expected_calls
    assert torch.equal(actual, expected if pos is None else expected[:, pos])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the CUDA prover")
@pytest.mark.parametrize("keep", [False, True])
def test_pcs_proof_bytes(monkeypatch, keep):
    monkeypatch.setattr(gpcs, "KEEP_TREES", keep)
    c = 10
    rng = np.random.default_rng(101)
    width = 1 << c
    base = 4 * width + 15
    monkeypatch.setattr(tables, "LOG_ROWS", c + 3)
    monkeypatch.setitem(tables.LAYOUT.ent, tables.EXP, (base, 0, width))
    data = np.zeros(8 * width, dtype=np.int32)
    hist = data[base:base + width]
    hist[:] = rng.integers(0, 512, size=width)
    pt = rng.integers(0, P, size=(4, c + 3))
    v = Ext(4).mle_eval(data, pt)
    claims = [("mult0", pt, {0: np.array([1, 0, 0, 0])}, v)]
    pcs_args = dict(cmax=c, queries=20, grind=4)

    def prove(sparse_rs):
        monkeypatch.setenv("ZK_EXP_SPARSE_RS", sparse_rs)
        tr = Transcript(b"mult-rs", 4)
        ctx = Ctx("commit", tr, **pcs_args)
        counts = ctx.chunks.take(("hist", 0), int(hist.sum()), exp_only=True)
        counts[base:base + width] += torch.from_numpy(hist).cuda()
        n = ctx.chunks.finish()
        llm.Proto.declare_mult(SimpleNamespace(ctx=ctx), n)
        pc = ctx.pcs
        assert pc.units["mult0"].encode_span == ((4, 6) if sparse_rs == "1" else None)
        tens = {"mult0": ctx.chunks.get(0)}
        pc.commit("mult0", tens)
        assert bool(pc.kept) == keep
        pc.open("mult0", claims, tens)
        pc.finish(lambda: iter([("mult0", tens)]))
        return proofio.dumps(tr.proof()["msgs"])

    dense = prove("0")
    sparse = prove("1")
    assert sparse == dense
    tv = Transcript(b"mult-rs", 4, msgs=proofio.loads(sparse))
    verifier = Ctx("verify", tv, **pcs_args)
    llm.Proto.declare_mult(SimpleNamespace(ctx=verifier), 1)
    pv = verifier.pcs
    pv.commit("mult0")
    pv.open("mult0", claims)
    pv.finish()
    tv.end_verify()
