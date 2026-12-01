"""Host verification of a saved proof (scripts/bench_e2e.py with BENCH_SAVE):
llm.verify(..., cpu=True) uses the compiled CPU core without a GPU.

usage: CUDA_VISIBLE_DEVICES= python -m scripts.verify_cpu PREFIX [REPEAT]
Loads the proof model on the host, the statement, C_W and the fixed-unit digests
(setup, not timed), then verifies REPEAT times (default 2) and prints each time.

Use --export-bundle --help or --verify-bundle --help for the optional registry
bundle path, which does not load the full model during verification.
"""
import argparse
import hashlib
import hmac
import json
import math
import pickle
import sys
import time
from pathlib import Path

import torch

from zk import model as mdl, llm, proofio, ext, gpcs, mhash, proto


_CONFIG_KEYS = set("L d nh nkv dh dff V theta qk_norm qkv_bias moe down_b".split())
_LAYER_INTS = set("E Kco eVmax eWd eWo eWu".split())
_BUNDLE_KEYS = set("version config scalars layers shape weight_commitment fixed_digests "
                   "transcript_hash commitment_parameters proof_parameters".split())


def _runtime_parameters():
    # GPCS binds its defaults at definition time; read the values its constructor
    # actually uses, rather than environment variables or mutable module constants.
    cmax, queries, grind = gpcs.GPCS.__init__.__defaults__
    return dict(
        transcript_hash="poseidon2" if mhash.TR_P2 else "blake3",
        commitment_parameters=dict(merkle_hash=mhash.MODE[0], cmax=cmax, queries=queries, grind=grind,
                                   merge_trees=llm.MERGE_TREES, weight_padding=llm.W_PACK_PAD,
                                   pack_padding=proto.PACK_PAD, pack_absolute=proto.PACK_ABS),
        proof_parameters=dict(extension_degree=llm.verify.__defaults__[0], mlp_slice=llm.MLP_SLICE,
                              attention_split=llm.ATT_SPLIT, attention_merge=llm.ATT_MERGE,
                              tile_merge=llm.TILE_MERGE_G),
    )


def _check_parameters(bundle):
    for group, expected in _runtime_parameters().items():
        actual = bundle[group]
        if isinstance(expected, dict):
            _keys(actual, expected, group.replace("_", " "))
            for name, value in expected.items():
                if type(actual[name]) is not type(value) or actual[name] != value:
                    raise ValueError(f"registry bundle {group.replace('_', ' ')} mismatch: {name}")
        elif type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"registry bundle {group.replace('_', ' ')} mismatch")


def _keys(obj, expected, label):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f"unexpected fields in {label}")


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def _int64(value):
    return type(value) is int and -(1 << 63) <= value < (1 << 63)


def _vector(values, size, label):
    if not isinstance(values, list) or len(values) != size or not all(map(_int64, values)):
        raise ValueError(f"invalid {label}")
    return values


def _digest(value, label):
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a 32-byte hex value")
    digest = bytes.fromhex(value)
    if len(digest) != 32:
        raise ValueError(f"{label} must be a 32-byte hex value")
    return digest


def _config(values):
    _keys(values, _CONFIG_KEYS, "model configuration")
    if values["moe"] is not None:
        raise ValueError("registry bundles currently support dense models")
    for key in ("L", "d", "nh", "nkv", "dh", "dff", "V", "down_b"):
        if not _int64(values[key]) or values[key] <= 0:
            raise ValueError(f"invalid model dimension: {key}")
    theta = values["theta"]
    if not (_int64(theta) or type(theta) is float and math.isfinite(theta)) or theta <= 0:
        raise ValueError("invalid RoPE base")
    if any(type(values[k]) is not bool for k in ("qk_norm", "qkv_bias")):
        raise ValueError("invalid model flags")
    return mdl.Cfg(**values)


def _validate_lengths(batch, context, generated):
    for name, value in (("batch", batch), ("context", context), ("generated", generated)):
        if not _int64(value) or value < 1 or value & (value - 1):
            raise ValueError(f"{name} must be a positive power of two")
    if context < 1 << llm.TILE:
        raise ValueError(f"context must be at least {1 << llm.TILE}")
    if generated > context:
        raise ValueError("generated must not exceed context")


def _validate_shape(cfg, batch, context, cb, cbv, generated):
    _validate_lengths(batch, context, generated)
    if cfg.dh != 1 << llm.TILE or cfg.nh % cfg.nkv:
        raise ValueError("invalid attention dimensions for proof shape")
    widths = (cfg.d, cfg.nh * cfg.dh, cfg.nkv * cfg.dh, cfg.dff)
    if not _int64(cb) or not llm.TILE <= cb < min(widths).bit_length() or any(w % (1 << cb) for w in widths):
        raise ValueError("CB must split the hidden, query, key/value and feed-forward widths evenly")
    if not _int64(cbv) or not 0 <= cbv < cfg.V.bit_length() or cfg.V % (1 << cbv):
        raise ValueError("CBV must split the vocabulary evenly")


def _layer_fields(cfg):
    qkv = (cfg.nh + 2 * cfg.nkv) * cfg.dh
    lists = {"eK": cfg.nkv, "eQ": cfg.nh, "eV": cfg.nkv}
    tensors = dict.fromkeys(("bias", "eWqkv", "eout", "kc"), qkv)
    tensors.update(eWg=cfg.dff, kcg=cfg.dff, vshift=cfg.nh)
    if cfg.qk_norm:
        tensors.update(dict.fromkeys(("Gqk", "eGqk", "kn"), (cfg.nh + cfg.nkv) * cfg.dh))
    return lists, tensors


def _read_layer(values, fields):
    lists, tensors = fields
    _keys(values, _LAYER_INTS | lists.keys() | tensors.keys(), "model layer")
    layer = mdl.QLayer()
    for name in _LAYER_INTS:
        if not _int64(values[name]):
            raise ValueError(f"invalid layer constant: {name}")
        setattr(layer, name, values[name])
    for name, size in lists.items():
        setattr(layer, name, _vector(values[name], size, name))
    for name, size in tensors.items():
        vector = values[name]
        _keys(vector, ("dtype", "values"), name)
        if vector["dtype"] != "int64":
            raise ValueError(f"invalid dtype for {name}")
        setattr(layer, name, torch.tensor(_vector(vector["values"], size, name), dtype=torch.int64, device="cpu"))
    return layer


def export_bundle(M, sh, commitment):
    """Serialize the trusted registry data for one dense, greedy proof shape."""
    cfg = _config(vars(M.cfg))
    shape = [sh.B, sh.S, sh.cb, sh.cbv, sh.ng]
    _validate_shape(cfg, *shape)
    fields = _layer_fields(cfg)
    layers = []
    for layer in M.layers:
        # Use the same constant selection as model.const_digest. Check that
        # this model has exactly the fields understood by the reader.
        values = {}
        for name, value in vars(layer).items():
            if name.startswith(("W", "_")) or name in ("bqkv", *mdl._CAPS):
                continue
            if torch.is_tensor(value):
                value = {"dtype": str(value.dtype).removeprefix("torch."), "values": value.tolist()}
            values[name] = value
        _read_layer(values, fields)
        layers.append(values)
    bundle = dict(version=1, config=vars(cfg), shape=shape, layers=layers, **_runtime_parameters(),
                  scalars={k: getattr(M, k) for k in mdl._MODEL_SCALARS}, weight_commitment=commitment.hex(),
                  fixed_digests={k: llm.fixed_digest(M, sh, 0, k).hex() for k in llm.FIXED_UNITS})
    return json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def load_bundle(data, expected_sha256):
    """Authenticate the bundle before using any of its configuration or digests."""
    if not hmac.compare_digest(hashlib.sha256(data).digest(), _digest(expected_sha256, "bundle SHA-256")):
        raise ValueError("registry bundle SHA-256 mismatch")
    bundle = json.loads(data, object_pairs_hook=_unique_fields)
    _keys(bundle, _BUNDLE_KEYS, "registry bundle")
    if type(bundle["version"]) is not int or bundle["version"] != 1:
        raise ValueError("unsupported registry bundle version")
    _check_parameters(bundle)
    M = mdl.QModel(_config(bundle["config"]))
    shape = _vector(bundle["shape"], 5, "proof shape")
    _validate_shape(M.cfg, *shape)
    _keys(bundle["scalars"], mdl._MODEL_SCALARS, "model constants")
    for key, value in bundle["scalars"].items():
        if not _int64(value):
            raise ValueError(f"invalid model constant: {key}")
        setattr(M, key, value)
    if not isinstance(bundle["layers"], list) or len(bundle["layers"]) != M.cfg.L:
        raise ValueError("invalid model layer count")
    fields = _layer_fields(M.cfg)
    M.layers = [_read_layer(layer, fields) for layer in bundle["layers"]]
    sh = llm.Shp(M.cfg, *shape)
    _keys(bundle["fixed_digests"], llm.FIXED_UNITS, "fixed-table digests")
    # The verifier reads the digest. It does not need the prover's cap bytes.
    M._tab_cache = {llm._fixed_key(M, sh, 0, k, {}): (_digest(v, k), None) for k, v in bundle["fixed_digests"].items()}
    return M, sh, _digest(bundle["weight_commitment"], "weight commitment")


def _token_rows(values, batch, count, vocab, label):
    if not isinstance(values, list) or len(values) != batch:
        raise ValueError(f"invalid {label} batch")
    for row in values:
        if any(not 0 <= n < vocab for n in _vector(row, count, label)):
            raise ValueError(f"out-of-range {label} token")
    return torch.tensor(values, dtype=torch.int64, device="cpu")


def verify_bundle(bundle, expected_sha256, proof, statement):
    M, sh, commitment = load_bundle(bundle, expected_sha256)
    _verify_statement(M, sh, commitment, proof, statement)


def _verify_statement(M, sh, commitment, proof, statement):
    fields = {"tokens", "targets"}
    if isinstance(statement, dict) and "nonce" in statement:
        fields.add("nonce")
    _keys(statement, fields, "statement")
    tokens = _token_rows(statement["tokens"], sh.B, sh.S, M.cfg.V, "input")
    targets = _token_rows(statement["targets"], sh.B, sh.ng, M.cfg.V, "output")
    nonce = _digest(statement["nonce"], "nonce") if "nonce" in statement else bytes(32)
    llm.verify(M, sh, tokens, targets, proofio.loads(proof), C_W=commitment, nc=nonce, cpu=True)


def _export_main(argv):
    parser = argparse.ArgumentParser(description="Export trusted verification data from a local checkpoint.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--generated", type=int, default=16)
    parser.add_argument("--block-bits", type=int, nargs=2, metavar=("CB", "CBV"))
    args = parser.parse_args(argv)
    try:
        _validate_lengths(args.batch, args.context, args.generated)
    except ValueError as error:
        parser.error(str(error))
    if not torch.cuda.is_available():
        parser.error("export requires a CUDA GPU to recompute the commitments")
    M = mdl.load_model(args.checkpoint, layers_on="cpu")
    try:
        cfg = _config(vars(M.cfg))
        block_bits = args.block_bits if args.block_bits is not None else llm.block_bits(cfg)
        shape = (args.batch, args.context, *block_bits, args.generated)
        _validate_shape(cfg, *shape)
    except ValueError as error:
        parser.error(str(error))
    sh = llm.Shp(M.cfg, *shape)
    data = export_bundle(M, sh, llm.weights_digest(M, sh))
    with args.bundle.open("xb") as output:
        output.write(data)
    print(json.dumps(dict(bundle_sha256=hashlib.sha256(data).hexdigest())))


def _verify_main(argv):
    parser = argparse.ArgumentParser(description="Verify on a CPU using an independently pinned registry bundle.")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("proof", type=Path)
    parser.add_argument("statement", type=Path)
    parser.add_argument("--bundle-sha256", required=True, help="expected digest obtained independently of the prover")
    args = parser.parse_args(argv)
    M, sh, commitment = load_bundle(args.bundle.read_bytes(), args.bundle_sha256)
    statement = json.loads(args.statement.read_bytes(), object_pairs_hook=_unique_fields)
    _verify_statement(M, sh, commitment, args.proof.read_bytes(), statement)
    print("proof verified")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--export-bundle":
        return _export_main(sys.argv[2:])
    if sys.argv[1] == "--verify-bundle":
        return _verify_main(sys.argv[2:])
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES="
    pre, rep = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2
    d = pickle.load(open(pre + ".pkl", "rb"))
    msgs = proofio.loads(open(pre + ".proof", "rb").read())
    ext.CPU[0] = True                                  # load onto the host
    M = mdl.load_model(d["model"], layers_on="cpu")
    ext.CPU[0] = False
    M.layers = M.layers[:d["L"]]
    M.cfg.L = d["L"]
    M._tab_cache = d["tab_cache"]
    sh = llm.Shp(M.cfg, *d["shape"])
    policy = llm.Policy(theta=d["theta"])
    for i in range(rep):
        t0 = time.time()
        llm.verify(M, sh, d["tokens"], d["targets"], msgs, C_W=d["cw"], policy=policy, nc=d["nc"], cpu=True)
        print(json.dumps(dict(B=d["shape"][0], S=d["shape"][1], L=d["L"], verify_cpu=round(time.time() - t0, 1),
                              threads=torch.get_num_threads())), flush=True)


if __name__ == "__main__":
    main()
