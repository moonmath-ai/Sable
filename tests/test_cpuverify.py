"""The host verifier (llm.verify(..., cpu=True): compiled core zk/cuda/vcore.cpp, no GPU) accepts an
honest proof of a toy model and rejects tampered ones; the verification runs in a subprocess with
no visible GPU."""
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from zk import model as mdl, llm, proofio
from scripts.verify_cpu import _export_main, _verify_main, export_bundle, load_bundle, verify_bundle
from tests.tiny import tiny_get
from tests.test_llm import statement

ROOT = Path(__file__).resolve().parents[1]
CFG = dict(L=2, d=256, nh=4, nkv=2, dh=128, dff=384, V=1024)
SH = (2, 256, 7, 7, 16)
if os.environ.get("CPUV_QKNORM"):            # Qwen3-shaped: QK-norm, two heads per column block
    CFG = dict(L=2, d=256, nh=4, nkv=2, dh=128, dff=512, V=1024, qk_norm=True, qkv_bias=False)
    SH = (2, 256, 8, 7, 16)


def _cpu(o):
    for k, v in list(vars(o).items()):
        if torch.is_tensor(v):
            setattr(o, k, v.cpu())


def prove(path):
    cfg = mdl.Cfg(**CFG)
    M = mdl.quantize_weights(cfg, tiny_get(cfg, 3))
    mdl.calibrate(M, torch.randint(0, cfg.V, (1, 256), generator=torch.Generator().manual_seed(1)))
    sh = llm.Shp(M.cfg, *SH)
    tokens, targets = statement(M, SH[0], SH[1], SH[4])
    cw = llm.weights_digest(M, sh)
    msgs = llm.prove(M, sh, tokens, targets, C_W=cw)
    llm.verify(M, sh, tokens, targets, msgs, C_W=cw)         # fills the fixed-unit digests (setup)
    Path(path + ".bundle").write_bytes(export_bundle(M, sh, cw))
    Path(path + ".statement").write_text(json.dumps(dict(tokens=tokens.tolist(), targets=targets.tolist())))
    _cpu(M)
    for Ly in M.layers:
        _cpu(Ly)
    # the verifier's own setup (model, statement) as a pickle; the prover's proof in the byte format
    pickle.dump(dict(M=M, tokens=tokens.cpu(), targets=targets.cpu() if torch.is_tensor(targets) else targets,
                     cw=cw), open(path, "wb"))
    open(path + ".proof", "wb").write(proofio.dumps(msgs))


def reject_bundle(fn, reason):
    try:
        fn()
    except ValueError as error:
        assert reason in str(error), str(error)
    else:
        raise AssertionError(f"expected rejection: {reason}")


def test_bundle_export_rejects_invalid_lengths_before_checkpoint_load(capsys):
    with patch.object(mdl, "load_model", side_effect=AssertionError("checkpoint load")):
        with pytest.raises(SystemExit) as error:
            _export_main(["model.pt", "registry.json", "--context", "128", "--generated", "256"])
    assert error.value.code == 2
    assert "generated must not exceed context" in capsys.readouterr().err


@pytest.mark.parametrize(("shape", "reason"), [
    ([1, 128, 7, 7, 256], "generated must not exceed context"),
    ([3, 128, 7, 7, 16], "batch must be a positive power of two"),
    ([1, 64, 7, 7, 16], "context must be at least 128"),
    ([1, 128, 8, 7, 16], "CB must split"),
    ([1, 128, 7, 11, 16], "CBV must split"),
])
def test_bundle_load_rejects_invalid_shape(shape, reason):
    cfg = mdl.Cfg(L=2, d=256, nh=2, nkv=1, dh=128, dff=512, V=1024)
    data = json.dumps(dict(version=1, config=vars(cfg), shape=shape, scalars={}, layers=[],
                           weight_commitment="", fixed_digests={})).encode()
    reject_bundle(lambda: load_bundle(data, hashlib.sha256(data).hexdigest()), reason)


def test_bundle_cli_checks_digest_before_opening_proof(tmp_path):
    bundle = tmp_path / "registry.json"
    bundle.write_bytes(b"{}")
    argv = [str(bundle), str(tmp_path / "missing.proof"), str(tmp_path / "missing.json"),
            "--bundle-sha256", "00" * 32]
    reject_bundle(lambda: _verify_main(argv), "SHA-256 mismatch")


def verify_bundle_child(path, digest):
    data = Path(path + ".bundle").read_bytes()
    proof = Path(path + ".proof").read_bytes()
    case = json.loads(Path(path + ".statement").read_bytes())
    with patch.object(mdl, "load_model", side_effect=AssertionError("checkpoint load")), \
            patch.object(torch, "load", side_effect=AssertionError("checkpoint load")):
        verify_bundle(data, digest, proof, case)
        reject_bundle(lambda: load_bundle(data, "00" * 32), "SHA-256 mismatch")
        reject_bundle(lambda: verify_bundle(data, digest, proof[:-1], case), "truncated")

        for field, reason in (("weight_commitment", "weight commitment differs"),
                              ("fixed_digests", "fixed unit tab"), ("layers", "invalid dtype")):
            changed = json.loads(data)
            if field == "weight_commitment":
                changed[field] = "00" * 32
            elif field == "fixed_digests":
                changed[field]["tab"] = "00" * 32
            else:
                changed[field][0]["bias"]["dtype"] = "float64"
            blob = json.dumps(changed).encode()
            pinned = hashlib.sha256(blob).hexdigest()
            reject_bundle(lambda: verify_bundle(blob, pinned, proof, case), reason)

        for field, index in (("tokens", 0), ("targets", -1)):
            changed = json.loads(Path(path + ".statement").read_bytes())
            changed[field][0][index] = (changed[field][0][index] + 1) % CFG["V"]
            reject_bundle(lambda: verify_bundle(data, digest, proof, changed), "lookup grinding")


def verify_child(path, bundle_sha256):
    """Runs without a GPU: 0 honest accepted and all tampered rejected."""
    verify_bundle_child(path, bundle_sha256)
    d = pickle.load(open(path, "rb"))
    d["msgs"] = proofio.loads(open(path + ".proof", "rb").read())
    M = d["M"]
    sh = llm.Shp(M.cfg, *SH)
    llm.verify(M, sh, d["tokens"], d["targets"], d["msgs"], C_W=d["cw"], cpu=True)
    rng = np.random.default_rng(0)
    idx = [i for i, m in enumerate(d["msgs"]) if isinstance(m, np.ndarray)]
    for i in rng.choice(idx, 8, replace=False):
        msgs = list(d["msgs"])
        m = np.ascontiguousarray(msgs[i]).copy()
        m.reshape(-1)[rng.integers(m.size)] += 1
        msgs[i] = m
        try:
            llm.verify(M, sh, d["tokens"], d["targets"], msgs, C_W=d["cw"], cpu=True)
        except Exception:
            continue
        raise AssertionError(f"tampered message {i} accepted")
    print("host verifier ok")


def test_cpu_verify_qknorm():
    r = subprocess.run([sys.executable, "-m", "tests.test_cpuverify"], cwd=ROOT, env=dict(os.environ, CPUV_QKNORM="1"),
                       capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    assert r.returncode == 0 and "host verifier ok" in r.stdout


def test_cpu_verify():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "proof.pkl")
        prove(path)
        bundle_sha256 = hashlib.sha256(Path(path + ".bundle").read_bytes()).hexdigest()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        r = subprocess.run([sys.executable, "-m", "tests.test_cpuverify", "child", path, bundle_sha256],
                           env=env, cwd=ROOT, capture_output=True, text=True)
        print(r.stdout[-2000:], r.stderr[-2000:])
        assert r.returncode == 0 and "host verifier ok" in r.stdout
    print("ok")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "child":
        verify_child(sys.argv[2], sys.argv[3])
    else:
        test_cpu_verify()
