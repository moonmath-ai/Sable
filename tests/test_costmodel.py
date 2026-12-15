"""Regression tests for the Sable cost model (costmodel/costmodel.py and
costmodel/costmodel_blackwell.py).

Stdlib-only and CPU-only: the cost model itself imports nothing but math,
dataclasses, copy and contextlib, so these tests run anywhere with pytest
and no GPU, torch, or network access.

Import arrangement: costmodel.py is written to be run as a script from
inside costmodel/ (``python3 costmodel.py``), and costmodel_blackwell.py
does a bare ``import costmodel as cm``. Importing them as the ``costmodel``
namespace package from the repo root would bind the wrong module, so this
file puts costmodel/ first on sys.path and imports both modules by bare
name, mirroring how the scripts run.

The exact values pinned here are the spec's published constants
(KoalaBear field, LogUp chunking, query counts). If the model changes,
these tests SHOULD fail -- update the values and the paper together.
"""

import copy
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "costmodel"))

import costmodel as cm
import costmodel_blackwell as cb

TINY = cm.Model("tiny", 1e6, 1e6, 2, 64, 256, 4, 2, d_h=64, V=1024)
LLAMA8 = cm.MODELS[0]  # Llama 3.1 8B
# Look the spec GLM up by name: main (2.0.0) appends a second,
# deployed "GLM-5.3-Flash*" entry, so MODELS[-1] is no longer this one.
GLM = next(m for m in cm.MODELS if m.name == "GLM-5.3-Flash")


@pytest.fixture(autouse=True)
def _reset_costmodel_globals():
    """proof_work/session_work mutate module globals (G, TARGET_BITS) and
    restore them, but reset anyway so tests never depend on run order."""
    cm.G = cm.G_BASE
    cm.TARGET_BITS = 103
    yield
    cm.G = cm.G_BASE
    cm.TARGET_BITS = 103


class TestPvBlocks:
    def test_single_row(self):
        assert cm.pv_blocks(1) == 1.0

    def test_one_full_block(self):
        assert cm.pv_blocks(4096) == 1.0

    def test_spillover_row(self):
        # Row 4096 starts a second block and pays nb + 1 = 3 partials.
        assert cm.pv_blocks(4097) == pytest.approx(4099 / 4097)

    def test_two_full_blocks(self):
        assert cm.pv_blocks(8192) == 2.0

    def test_two_blocks_plus_one(self):
        assert cm.pv_blocks(8193) == pytest.approx(16388 / 8193)

    def test_four_blocks(self):
        # Rows 0..4095 pay 1, 4096..8191 pay 3, 8192..12287 pay 4,
        # 12288..16383 pay 5: (4096 + 12288 + 16384 + 20480) / 16384.
        assert cm.pv_blocks(16384) == 3.25

    def test_session_offset(self):
        # Rows 4096..8191 all sit in the second block: 3 partials each.
        assert cm.pv_blocks(4096, P0=4096) == 3.0

    def test_monotone(self):
        assert cm.pv_blocks(16384) >= cm.pv_blocks(8192) >= cm.pv_blocks(4096) >= 1.0


class TestSumMinSlots:
    def test_zero(self):
        assert cm.sum_min_slots(0) == 0.0

    def test_one(self):
        assert cm.sum_min_slots(1) == 1.0

    def test_below_cap(self):
        assert cm.sum_min_slots(100) == 5050.0
        assert cm.sum_min_slots(2048) == 2098176.0

    def test_above_cap(self):
        # 2048*2049/2 + 2048*2048
        assert cm.sum_min_slots(4096) == 6292480.0

    def test_monotone(self):
        assert cm.sum_min_slots(10000) > cm.sum_min_slots(2048) > cm.sum_min_slots(100)


class TestNUnits:
    def test_zero_work_is_one_unit(self):
        assert cm.n_units(0, 0, "P") == 1

    def test_exact_boundaries(self):
        assert cm.n_units(2**31, 0, "P") == 2
        assert cm.n_units(0, 2**30, "P") == 2
        assert cm.n_units(2**31, 2**30, "P8") == 4

    def test_mode_c_same_bytes_as_p(self):
        assert cm.n_units(10**9, 10**9, "C") == cm.n_units(10**9, 10**9, "P")

    def test_monotone_in_work(self):
        assert cm.n_units(10**9, 0, "P") <= cm.n_units(10**9, 10**9, "P")


class TestQueries:
    def test_mode_p_base(self):
        # rho = 1/4: ceil((103 - 30) / -log2(sqrt(1/4) + 0.01)) = 76
        assert cm.queries("P", cm.BASE) == 76

    def test_mode_p_opt(self):
        # rho = 1/2 (rate_half): 153
        assert cm.queries("P", cm.OPT) == 153

    def test_mode_c_base(self):
        assert cm.queries("C", cm.BASE) == 76

    def test_mode_p8_opt(self):
        assert cm.queries("P8", cm.OPT) == 153


class TestUnitsFor:
    def test_base_unchanged(self):
        assert cm.units_for("P", cm.BASE) == cm.MODES["P"]

    def test_opt_scales_costs(self):
        u = cm.units_for("P", cm.OPT)
        assert u["c_commit"] == pytest.approx(cm.MODES["P"]["c_commit"] * 0.6)
        assert u["c_lookup"] == pytest.approx(cm.MODES["P"]["c_lookup"] * 0.7)
        assert u["c_rel"] == pytest.approx(cm.MODES["P"]["c_rel"] * 0.5)

    def test_does_not_mutate_modes(self):
        cm.units_for("P", cm.OPT)
        assert cm.MODES["P"]["c_commit"] == 3.9e-10


class TestAcc:
    def test_lut(self):
        t = [0, 0, 0]
        cm.acc(t, "lut", 5)
        assert t == [5, 5, 0]

    def test_idx(self):
        t = [0, 0, 0]
        cm.acc(t, "idx", 2)
        assert t == [30, 0, 30]

    def test_zero_n_is_noop(self):
        t = [1, 2, 3]
        cm.acc(t, "mul", 0)
        assert t == [1, 2, 3]

    def test_uses_active_table(self):
        # proof_work switches the active gadget table; acc follows it.
        cm.G = cm.G_TUPLE
        t = [0, 0, 0]
        cm.acc(t, "req", 1)
        assert t == [1, 2, 2]


class TestModel:
    def test_defaults(self):
        m = cm.Model("x", 1e9, 1e9, 2, 64, 128, 2, 1)
        assert m.d_h == 128
        assert m.V == 128256
        assert m.kind == "dense"
        assert m.extra == {}

    def test_models_list(self):
        # Presence, not exact count/order: main adds models (e.g. the
        # deployed "GLM-5.3-Flash*" in 2.0.0) without breaking these tests.
        names = {m.name for m in cm.MODELS}
        assert {
            "Llama 3.1 8B",
            "Qwen2.5-32B",
            "Mixtral-8x7B",
            "Llama 3.1 70B",
            "Llama 3.1 405B",
            "GLM-5.3-Flash",
        } <= names
        kinds = {m.name: m.kind for m in cm.MODELS}
        assert kinds["Llama 3.1 8B"] == "dense"
        assert kinds["Qwen2.5-32B"] == "dense"
        assert kinds["Mixtral-8x7B"] == "dense"
        assert kinds["Llama 3.1 70B"] == "dense"
        assert kinds["Llama 3.1 405B"] == "dense"
        assert kinds["GLM-5.3-Flash"] == "glm"
        assert GLM.extra == {"n_kda": 34, "n_sparse": 11}


class TestConstants:
    def test_kda(self):
        assert cm.KDA_PAIRS == 64.5
        assert cm.KDA_LUT_PER_HEAD == 2191.0
        assert cm.KDA_CARRY == 5300224

    def test_tables(self):
        assert cm.TABLE_FIXED == 6 * 2**24
        assert cm.TABLE_KDA == 36831232
        assert cm.LOGUP_CHUNK == 2**30

    def test_modes(self):
        assert set(cm.MODES) == {"P", "P8", "C"}
        assert cm.EXT_BYTES == {"P": 16, "P8": 32, "C": 16}
        assert set(cm.BASE.values()) == {False}
        assert set(cm.OPT.values()) == {True}
        assert len(cm.FLAGS) == 5


class TestFmtT:
    @pytest.mark.parametrize(
        "seconds, expected",
        [
            (5, "5.0 s"),
            (65, "65 s"),
            (119, "119 s"),
            (120, "2.0 min"),
            (300, "5.0 min"),
            (600, "10 min"),
            (3600, "60 min"),
            (7200, "2.0 h"),
        ],
    )
    def test_fmt_t(self, seconds, expected):
        assert cm.fmt_t(seconds) == expected


class TestNode8:
    def test_dense(self):
        assert cm.node8("dense") == pytest.approx(4.8)

    def test_glm(self):
        assert cm.node8("glm") == 4.5


class TestCheckFields:
    def test_field_checks_pass(self):
        # KoalaBear p = 2**31 - 2**24 + 1: p % 4 == 1, 2-adicity 24,
        # X^4 - 3 / X^8 - 3 irreducible (Capelli). Prints diagnostics.
        assert cm.check_fields() is None


class TestCarriedState:
    def test_zero_prefix(self):
        assert cm.carried_state(TINY, 0) == 0

    def test_dense(self):
        # L * 2 * n_kv * d_h * P0
        assert cm.carried_state(TINY, 10) == 2 * 2 * 2 * 64 * 10

    def test_glm(self):
        assert cm.carried_state(GLM, 3) == 7744 * 3 + 34 * cm.KDA_CARRY


class TestStatePerPosition:
    def test_dense(self):
        assert cm.state_per_position(TINY) == 2 * 2 * 2 * 64

    def test_glm(self):
        # n_sparse * (576 + 128)
        assert cm.state_per_position(GLM) == 11 * 704


class TestDenseLayerPerToken:
    def test_returns_numeric_triple(self):
        # Counts are numeric but float-typed: pv_blocks() returns a float
        # average, so the accumulated totals are floats.
        t = cm.dense_layer_per_token(TINY, 4096)
        assert len(t) == 3
        assert all(isinstance(x, (int, float)) and x >= 0 for x in t)

    def test_deterministic(self):
        assert cm.dense_layer_per_token(TINY, 4096) == cm.dense_layer_per_token(TINY, 4096)

    def test_fused_differs(self):
        # The fused gadgets (srq, rope8, srlut, srreq) live only in G_FUSED;
        # proof_work selects that table when the profile asks for fusion.
        cm.G = cm.G_FUSED
        assert cm.dense_layer_per_token(TINY, 4096, fused=True) != cm.dense_layer_per_token(
            TINY, 4096, fused=False
        )

    def test_non_decreasing_in_context(self):
        small = cm.dense_layer_per_token(TINY, 4096)
        big = cm.dense_layer_per_token(TINY, 16384)
        assert all(b >= s for b, s in zip(big, small))

    def test_experts_add_index_bits(self):
        plain = cm.dense_layer_per_token(TINY, 4096)
        experts = cm.Model(
            "tiny-exp", 1e6, 1e6, 2, 64, 256, 4, 2, d_h=64, V=1024,
            extra=dict(experts=(2, 8)),
        )
        exp = cm.dense_layer_per_token(experts, 4096)
        # 2 active experts of 8: 2 * ceil(log2(8)) = 6 Boolean bits.
        assert exp[0] == plain[0] + 6
        assert exp[1] == plain[1]
        assert exp[2] == plain[2] + 6


class TestGlmMixer:
    def test_returns_numeric_triple(self):
        # Counts are numeric but float-typed for kda: KDA_PAIRS is 64.5,
        # so the accumulated totals are floats.
        for layer in ("kda", "sparse"):
            t = cm.glm_mixer_per_token(GLM, layer)
            assert len(t) == 3
            assert all(isinstance(x, (int, float)) and x >= 0 for x in t)

    def test_deterministic(self):
        assert cm.glm_mixer_per_token(GLM, "kda") == cm.glm_mixer_per_token(GLM, "kda")

    def test_layers_differ(self):
        assert cm.glm_mixer_per_token(GLM, "kda") != cm.glm_mixer_per_token(GLM, "sparse")

    def test_fused_differs(self):
        # The fused gadgets (srq, rope8) live only in G_FUSED; proof_work
        # selects that table when the profile asks for fusion.
        cm.G = cm.G_FUSED
        assert cm.glm_mixer_per_token(GLM, "sparse", fused=True) != cm.glm_mixer_per_token(
            GLM, "sparse", fused=False
        )


class TestProofWork:
    def test_positive_and_finite(self):
        w, info = cm.proof_work(TINY, 256, 16)
        assert w > 0 and math.isfinite(w)
        assert {"committed", "lookups", "rel", "chunks", "units"} <= set(info)
        assert all(v > 0 for v in (info["committed"], info["lookups"], info["rel"]))

    def test_chunks_and_units_consistent(self):
        _, info = cm.proof_work(TINY, 256, 16)
        assert info["chunks"] == math.ceil(info["lookups"] / cm.LOGUP_CHUNK)
        assert info["units"] == cm.n_units(info["committed"], info["lookups"], "P")

    def test_breakdown_fractions_sum_to_one(self):
        _, info = cm.proof_work(TINY, 256, 16, breakdown=True)
        total = sum(info[k] for k in ("commit", "lookup", "rel", "forward", "fixed"))
        assert total == pytest.approx(1.0)

    def test_deterministic(self):
        a = cm.proof_work(TINY, 256, 16)
        b = cm.proof_work(TINY, 256, 16)
        assert a == b

    def test_opt_cheaper_than_base(self):
        # At realistic size the per-element savings beat the bigger tables.
        base = cm.proof_work(LLAMA8, 4096, 512, prof=cm.BASE)[0]
        opt = cm.proof_work(LLAMA8, 4096, 512, prof=cm.OPT)[0]
        assert opt < base

    def test_mode_c_cheaper_than_p(self):
        p = cm.proof_work(TINY, 256, 16, mode="P")[0]
        c = cm.proof_work(TINY, 256, 16, mode="C")[0]
        assert c < p

    def test_batch_shares_fixed_costs(self):
        w1 = cm.proof_work(TINY, 256, 16, B=1)[0]
        w4 = cm.proof_work(TINY, 256, 16, B=4)[0]
        assert w1 < w4 < 4 * w1

    def test_global_table_restored(self):
        assert cm.G is cm.G_BASE
        cm.proof_work(TINY, 256, 16, prof=cm.OPT)
        assert cm.G is cm.G_BASE

    def test_session_turn_costs_more(self):
        fresh = cm.proof_work(TINY, 256, 16, P0=0)[0]
        continued = cm.proof_work(TINY, 256, 16, P0=128)[0]
        assert continued > fresh

    def test_p0_requires_global_attention(self):
        with pytest.raises(AssertionError):
            cm.proof_work(TINY, 256, 16, P0=128, global_every=2)


class TestProofSize:
    def test_positive(self):
        units, size, verify = cm.proof_size(TINY, 256, 16)
        assert units >= 1 and size > 0 and verify > 1

    def test_grows_with_context(self):
        _, size_small, _ = cm.proof_size(LLAMA8, 4096, 512)
        _, size_big, _ = cm.proof_size(LLAMA8, 16384, 512)
        assert size_big > size_small

    def test_units_match_proof_work(self):
        units, _, _ = cm.proof_size(TINY, 256, 16)
        _, info = cm.proof_work(TINY, 256, 16)
        assert units == info["units"]


class TestUnitShape:
    def test_keys_and_queries(self):
        u = cm.unit_shape(TINY, 256, 16, 1, "P", cm.BASE)
        assert set(u) == {"units", "trees", "rounds", "q", "cols", "path", "cap_nodes"}
        assert u["q"] == cm.queries("P", cm.BASE)
        assert u["cols"] >= 1
        assert u["path"] == cm.DEPTH - int(math.log2(u["q"]))


class TestRecursionWork:
    def test_positive(self):
        w, cells, layers = cm.recursion_work(TINY, 256, 16)
        assert w > 0 and cells > 0 and layers >= 1

    def test_more_prev_trees_costs_more(self):
        w0 = cm.recursion_work(TINY, 256, 16, n_prev=0)[0]
        w2 = cm.recursion_work(TINY, 256, 16, n_prev=2)[0]
        assert w2 > w0

    def test_deterministic(self):
        assert cm.recursion_work(TINY, 256, 16) == cm.recursion_work(TINY, 256, 16)


class TestTotalWork:
    def test_no_recursion_equals_proof_work(self):
        assert cm.total_work(TINY, 256, 16, prof=cm.BASE, recurse=False) == cm.proof_work(
            TINY, 256, 16, prof=cm.BASE
        )[0]

    def test_with_recursion_larger(self):
        assert cm.total_work(TINY, 256, 16, prof=cm.BASE) > cm.proof_work(
            TINY, 256, 16, prof=cm.BASE
        )[0]


class TestSessionWork:
    def test_positive_finite_deterministic(self):
        w = cm.session_work(TINY, 2, 128, 8)
        assert w > 0 and math.isfinite(w)
        assert cm.session_work(TINY, 2, 128, 8) == w

    def test_target_bits_restored(self):
        cm.session_work(TINY, 2, 128, 8)
        assert cm.TARGET_BITS == 103

    def test_stateless_costs_more(self):
        stateful = cm.session_work(TINY, 2, 128, 8, stateless=False)
        stateless = cm.session_work(TINY, 2, 128, 8, stateless=True)
        assert stateless > stateful

    def test_whole_and_checkpoint(self):
        whole = cm.whole_session_work(TINY, 4, 128, 8)
        assert whole > 0 and math.isfinite(whole)
        # Checkpoints at turns 1, 2, 4 include the whole-session proof
        # plus strictly positive earlier ones.
        assert cm.checkpoint_work(TINY, 4, 128, 8) > whole


class TestBlackwellShares:
    def test_shares_sum_to_one(self):
        for name in list(cb.WORK) + list(cb.MIX_DIRECT):
            shares = cb.shares(name)
            assert sum(shares.values()) == pytest.approx(1.0)
            assert all(0 < f <= 1 for f in shares.values())

    def test_mix_direct_exact(self):
        assert cb.shares("forward") == {"tensor": 0.6, "dram": 0.3, "alu": 0.1}
        assert cb.shares("wred") == {"pcie": 0.5, "dram": 0.25, "imad": 0.15, "alu": 0.1}
        assert cb.shares("hash") == {"alu": 1.0}


class TestBlackwellMult:
    def test_positive(self):
        for name in list(cb.WORK) + list(cb.MIX_DIRECT):
            for scn in cb.SCENARIOS:
                assert cb.mult(name, scn) > 0

    def test_ordering_low_central_high(self):
        # low = pessimistic for RTX (slowest), high = optimistic (fastest).
        for name in list(cb.WORK) + list(cb.MIX_DIRECT):
            assert cb.mult(name, "low") >= cb.mult(name, "central") >= cb.mult(name, "high")


class TestBlackwellThroughput:
    def test_rtx_thr_central(self):
        thr = cb.rtx_thr(cb.SCENARIOS["central"])
        # 188 SMs x 2.617 GHz x 64 IMAD lanes
        assert thr["imad"] == pytest.approx(188 * 2.617e9 * 64, rel=1e-9)
        # GDDR7 1.792 TB/s effective
        assert thr["dram"] == pytest.approx(1.792e12, rel=1e-9)

    def test_h100_thr(self):
        assert cb.H100_THR["imad"] == pytest.approx(132 * 64 * 1.98e9, rel=1e-9)
        assert cb.H100_THR["dram"] == 3.35e12
        assert cb.H100_THR["tensor"] == 1979e12
        assert cb.H100_THR["pcie"] == 64e9


class TestBlackwellContext:
    def test_reprices_and_restores(self):
        orig_modes = {m: dict(u) for m, u in cm.MODES.items()}
        # Deepcopy: blackwell() reprices MODES in place, so a bare reference
        # would be mutated along with cm.MODES and the restore check below
        # would compare the restored table against itself.
        orig = {k: copy.deepcopy(getattr(cm, k)) for k in cb._GLOBALS}
        with cb.blackwell():
            assert cm.MODES["P"]["c_commit"] == pytest.approx(
                orig_modes["P"]["c_commit"] * cb.mult("commit")
            )
            assert cm.C_MAC == pytest.approx(orig["C_MAC"] * cb.mult("forward"))
            assert cm.NODE_HASH_BPS == pytest.approx(orig["NODE_HASH_BPS"] / cb.mult("hash"))
        assert cm.MODES == orig_modes
        for k, v in orig.items():
            assert getattr(cm, k) == v

    def test_proof_work_repricing_applies(self):
        outside = cm.proof_work(TINY, 256, 16)[0]
        with cb.blackwell():
            inside = cm.proof_work(TINY, 256, 16)[0]
        assert inside > 0 and math.isfinite(inside)
        assert inside != outside

    def test_scenarios_differ(self):
        with cb.blackwell("low"):
            low = cm.proof_work(TINY, 256, 16)[0]
        with cb.blackwell("central"):
            central = cm.proof_work(TINY, 256, 16)[0]
        with cb.blackwell("high"):
            high = cm.proof_work(TINY, 256, 16)[0]
        assert low != central != high


class TestBlackwellNode8Usd:
    def test_node8(self):
        # 8 cards share one PCIe fabric; no RTX_PER_CARD factor here.
        assert cb.node8("dense") == pytest.approx(6.4)
        assert cb.node8("glm") == pytest.approx(6.0)

    def test_usd_per_mtok(self):
        assert cb.usd_per_mtok(3600, 1_000_000) == pytest.approx(1.30)

    def test_fmt_delegates(self):
        assert cb.fmt(65) == "65 s"
