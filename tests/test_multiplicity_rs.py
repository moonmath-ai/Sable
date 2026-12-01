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
def test_rs_batches_against_reference(monkeypatch, selected):
    c, ncols, span = 6, 9, (3, 5)
    msg = np.zeros((ncols, 1 << c), dtype=np.int32)
    msg[3:5] = np.random.default_rng(42).integers(0, P, size=(2, 1 << c))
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
    assert calls == [1, 1]
    assert torch.equal(actual, expected if pos is None else expected[:, pos])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the CUDA prover")
@pytest.mark.parametrize("keep", [False, True])
def test_pcs_proof_bytes(monkeypatch, keep):
    monkeypatch.setattr(gpcs, "KEEP_TREES", keep)
    c = 10
    rng = np.random.default_rng(101)
    data = np.zeros((8, 1 << c), dtype=np.int32)
    data[4:6] = rng.integers(0, P, size=(2, 1 << c))
    tens = {"m": torch.from_numpy(data).cuda()}
    pt = rng.integers(0, P, size=(4, c + 3))
    v = Ext(4).mle_eval(data.ravel(), pt)
    claims = [("m", pt, {0: np.array([1, 0, 0, 0])}, v)]
    items = [("m", 1, c + 3)]

    def prove(span):
        tr = Transcript(b"mult-rs", 4)
        pc = gpcs.GPCS(tr, True, cmax=c, queries=20, grind=4)
        pc.declare("m", items)
        pc.units["m"].encode_span = span
        pc.commit("m", tens)
        assert bool(pc.kept) == keep
        pc.open("m", claims, tens)
        pc.finish(lambda: iter([("m", tens)]))
        return proofio.dumps(tr.msgs)

    dense = prove(None)
    sparse = prove((4, 6))
    assert sparse == dense
    tv = Transcript(b"mult-rs", 4, msgs=proofio.loads(sparse))
    pv = gpcs.GPCS(tv, False, cmax=c, queries=20, grind=4)
    pv.declare("m", items)
    pv.commit("m")
    pv.open("m", claims)
    pv.finish()
