from types import SimpleNamespace

import numpy as np
import pytest
import torch

from zk import ext, gpcs, llm, logup, model, proofio, rs, tables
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


def reference_encode(cols, c, pos=None, *, out=None):
    cw = torch.from_numpy(rs.encode_ref(torch.stack(cols).numpy(), c + 1).astype(np.int32))
    return cw if out is None else out.copy_(cw)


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
        return reference_encode(cols, c, pos, out=out)

    monkeypatch.setattr(gpcs, "encode_cols", reference)
    monkeypatch.setattr(gpcs, "_dev", lambda: "cpu")
    monkeypatch.setattr(gpcs, "CHUNK", 2)  # all-zero batches on both sides, active span crosses a batch
    pos = torch.tensor([125, 3, 0, 3, 64]) if selected else None
    actual = torch.cat(list(gpcs.encoded_batches(torch.from_numpy(msg).unbind(), c, pos, span)))
    assert calls == expected_calls
    assert torch.equal(actual, expected if pos is None else expected[:, pos])


@pytest.fixture
def attention_tile(monkeypatch):
    """One 128x128 tile with an EXP histogram that straddles two PCS columns."""
    c = 10
    width = 1 << c
    base = 4 * width + 15
    monkeypatch.setattr(llm, "ATT_SPLIT", False)
    monkeypatch.setattr(tables, "LOG_ROWS", c + 3)
    monkeypatch.setitem(tables.LAYOUT.ent, tables.EXP, (base, 0, width))
    bins = np.random.default_rng(101).integers(width, size=128 * 128)
    bins[:512] = 0  # also exercise the host multiplicity store's uint8 overflow path on CUDA
    hist = np.bincount(bins, minlength=width).astype(np.int32)
    expected = np.bincount(base + bins, minlength=8 * width).astype(np.int32)

    def count(ctx):
        cfg = model.Cfg(L=1, d=128, nh=1, nkv=1, dh=128, dff=128, V=128)
        sh = llm.Shp(cfg, B=1, S=128, cb=7, cbv=7, ngen=1)
        proto = llm.Proto(ctx, SimpleNamespace(cfg=cfg), sh, None, None)
        proto.wit[0] = SimpleNamespace(att=[{"hist": torch.from_numpy(hist[None]).to(ext.dev())}])
        proto.step_att(0, [0])
        assert ctx.chunks.assign == {("0.g0.tiles", 0): 0}
        assert ctx.chunks.cur_n == len(bins)
        return proto

    return c, expected, count


def test_attention_histogram_to_pcs_codewords(monkeypatch, attention_tile):
    c, expected, count = attention_tile
    monkeypatch.setattr(ext, "CPU", [True])
    monkeypatch.setattr(gpcs, "encode_cols", reference_encode)
    monkeypatch.setenv("ZK_EXP_SPARSE_RS", "1")
    ctx = Ctx("commit", None, cmax=c)
    proto = count(ctx)
    np.testing.assert_array_equal(ctx.chunks.cur.numpy(), expected)
    proto.declare_mult(1)
    unit = ctx.pcs.units["mult0"]
    assert unit.encode_span == (4, 6)
    cols = unit.columns({"mult0": ctx.chunks.cur}, c)
    sparse = torch.cat(list(gpcs.encoded_batches(cols, c, span=unit.encode_span)))
    assert torch.equal(sparse, reference_encode(cols, c))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the CUDA prover")
@pytest.mark.parametrize("keep", [False, True])
def test_pcs_proof_bytes(monkeypatch, keep, attention_tile):
    monkeypatch.setattr(gpcs, "KEEP_TREES", keep)
    c, data, count = attention_tile
    pt = np.random.default_rng(102).integers(0, P, size=(4, c + 3))
    v = Ext(4).mle_eval(data, pt)
    claims = [("mult0", pt, {0: np.array([1, 0, 0, 0])}, v)]
    pcs_args = dict(cmax=c, queries=20, grind=4)

    def prove(sparse_rs):
        monkeypatch.setenv("ZK_EXP_SPARSE_RS", sparse_rs)
        tr = Transcript(b"mult-rs", 4)
        ctx = Ctx("commit", tr, **pcs_args)
        proto = count(ctx)
        proto.declare_mult(ctx.chunks.finish())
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
