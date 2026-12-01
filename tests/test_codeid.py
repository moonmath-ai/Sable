"""Cache identity: the code identity covers the circuit-affecting ZK_* settings (a record made with
ZK_ALG_CONST_OK=1 or ZK_LOGUP_GRIND=0 must not load in a run without it) and the C sources; per-shape array
directories are stamped before their first array and refused when unstamped or made by other code."""
import os
import subprocess
import sys

from zk.recur import codeid

class _Raises:
    def __enter__(self):
        return self

    def __exit__(self, t, e, tb):
        assert t is RuntimeError, f"expected RuntimeError, got {t}"
        return True


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _id(env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("ZK_")}
    e.update(env, PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-c", "from zk.recur import codeid; print(codeid.code_id())"],
                          env=e, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def test_settings_enter_identity():
    base = _id({})
    assert _id({"ZK_EXP_SPARSE_RS": "0"}) == base
    assert _id({"ZK_L1GPU": "1", "ZK_L1RESIDENT": "1", "ZK_MEMLOG": "1", "ZK_WD_SILENT": "10800"}) == base
    for k, v in (("ZK_ALG_CONST_OK", "1"), ("ZK_LOGUP_GRIND", "0"), ("ZK_LAYER_MERGE", "0"), ("ZK_HASH", "poseidon2"),
                 ("ZK_SOMETHING_NEW", "1")):
        assert _id({k: v}) != base, k


def test_c_sources_hashed():
    assert ".c" in codeid._EXT
    assert os.path.exists(os.path.join(ROOT, "zk", "cuda", "l1depth.c"))


def test_guard_dir(tmp_path):
    d = tmp_path / "new"
    codeid.guard_dir(str(d), "new")                         # new: stamped
    assert (d / "codeid").read_text().strip() == codeid.code_id()
    old = tmp_path / "old"
    old.mkdir()
    (old / "kind.npy").write_bytes(b"x")                    # arrays without a stamp: older code
    with _Raises():
        codeid.guard_dir(str(old), "old")
    other = tmp_path / "other"
    other.mkdir()
    (other / "codeid").write_text("0123456789abcdef\n")
    with _Raises():
        codeid.guard_dir(str(other), "other")
    empty = tmp_path / "empty"
    empty.mkdir()
    codeid.guard_dir(str(empty), "empty")                   # an empty directory is new
    assert (empty / "codeid").exists()


def test_register_one_d_per_base():
    import numpy as np
    from zk.recur import alg

    class G:
        def __init__(self):
            self.nprov, self.byval = {}, {}
    X = np.arange(8 * 3, dtype=np.int64).reshape(8, 3)
    n4, n8 = [], []
    for j in range(3):
        v = alg.V((1, 2, 3, 4)); v.n = 100 + j; n4.append(v)
        w = alg.V(tuple(range(8))); w.n = 200 + j; n8.append(w)
    g = G()
    alg.register(g, X[:4], n4, 4)
    alg.register(g, X, n8, 8)                               # same base, other D: must not overwrite the D=4 links
    assert alg.lookup(g, X[:4], 4) == [100, 101, 102]
    assert alg.lookup(g, X, 8) is None                      # the table holds one D per base


if __name__ == "__main__":
    test_settings_enter_identity()
    test_c_sources_hashed()
    test_register_one_d_per_base()
    print("ok")
