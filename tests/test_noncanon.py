"""The committed columns' range check (gpcs._note_noncanon) and the LogUp chunks' host storage."""
import numpy as np
import pytest
import torch

from zk import gpcs, logup, tables
from zk.field import P

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the CUDA prover")


@pytest.fixture(autouse=True)
def clean():
    gpcs._NONCANON.clear()
    yield
    gpcs._NONCANON.clear()


def _cols(k, n):
    x = np.random.default_rng(7).integers(0, P, size=(k, n)).astype(np.int32)
    x[0, 0], x[-1, -1] = P - 1, 0
    return torch.from_numpy(x).cuda()


@pytest.mark.parametrize("c", [5, 10, 17])
@pytest.mark.parametrize("sel", [False, True])
def test_bad_values_are_found(c, sel):
    n = 1 << c
    pos = torch.tensor([0, 3, 2 * n - 1], device="cuda") if sel else None
    good = _cols(3, n)
    gpcs.encode_cols(list(good.unbind()), c, pos)
    gpcs.noncanon_check()                               # all canonical, P - 1 included
    for v in (-1, P - 1, P, 2 ** 31 - 1, -2 ** 31):
        for k, i in ((0, 0), (1, n // 2), (2, n - 1)):
            x = good.clone()
            x[k, i] = v
            gpcs.encode_cols(list(x.unbind()), c, pos)
            if 0 <= v < P:
                gpcs.noncanon_check()
                continue
            gpcs.encode_cols(list(good.unbind()), c, pos)       # a later good batch does not clear it
            with pytest.raises(ValueError, match="outside"):
                gpcs.noncanon_check()
            gpcs.noncanon_check()                       # read once, then cleared


def test_short_columns_are_checked():
    x = _cols(2, 64)
    x[1, 40] = P
    gpcs.encode_cols([x[0], x[1, :48].clone()], 6)      # the second is zero-padded
    with pytest.raises(ValueError):
        gpcs.noncanon_check()


@pytest.mark.parametrize("shared", [False, True])
def test_chunk_storage(monkeypatch, shared):
    """Counts above the uint8 range survive in both storages; only the shared one is in shared memory."""
    monkeypatch.setattr(tables, "LOG_ROWS", 12)
    ch = logup.Chunks(shared=shared)
    want = []
    for j in range(3):
        m = ch.take(("d", j), logup.LIMIT)
        v = torch.from_numpy(np.random.default_rng(j).integers(0, 600, size=1 << 12).astype(np.int32)).cuda()
        m += v
        want.append(v)
    ch.finish()
    for j, v in enumerate(want):
        assert ch.store[j][0].is_shared() == shared
        assert torch.equal(ch.get(j).view(-1), v)
