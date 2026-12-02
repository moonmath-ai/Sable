"""Check the Sable reference model's carried rows on CPU without a GPU proof."""

import os
import subprocess
import sys
from pathlib import Path

import torch

from tests.tiny import tiny_get
from zk import ext, model


GENERATED = 16


def forward_rows(network, tokens, cos, sin, caches, offset):
    hidden = network.emb[tokens].to(torch.int64)
    for layer, cache in zip(network.layers, caches, strict=True):
        hidden = model.layer_forward(network, layer, hidden, 1, tokens.numel(), cos, sin,
                                     cache=cache, pos0=offset)
    return model.final_logits(network, hidden)


def greedy(network, logits, cos, sin, caches, offset):
    reply = []
    for position in range(offset, offset + GENERATED):
        token = logits[-1:].argmax(dim=1)
        reply.append(token)
        if position + 1 < offset + GENERATED:
            logits = forward_rows(network, token, cos, sin, caches, position)
    return torch.cat(reply)


@torch.no_grad()
def main():
    ext.CPU[0] = True
    cfg = model.Cfg(L=2, d=256, nh=2, nkv=1, dh=128, dff=384, V=1024,
                    qk_norm=True, qkv_bias=False)
    network = model.quantize_weights(cfg, tiny_get(cfg, device="cpu"))
    model.calibrate(network, torch.randint(cfg.V, (1, 256), generator=torch.Generator().manual_seed(1)))
    rng = torch.Generator().manual_seed(27)
    first_prompt = torch.randint(cfg.V, (113,), generator=rng)
    second_input = torch.randint(cfg.V, (112,), generator=rng)
    max_rows = first_prompt.numel() + GENERATED + second_input.numel() + GENERATED
    cos, sin = model.rope_tables(cfg, max_rows)
    saved = [{} for _ in network.layers]
    first_logits = forward_rows(network, first_prompt, cos, sin, saved, 0)
    first_reply = greedy(network, first_logits, cos, sin, saved, first_prompt.numel())
    prompt = torch.cat((first_prompt, first_reply, second_input))
    new_rows = torch.cat((first_reply[-1:], second_input))
    fresh = [{} for _ in network.layers]
    expected = forward_rows(network, prompt, cos, sin, fresh, 0)
    offset = first_prompt.numel() + first_reply.numel() - 1
    for actual, reference in zip(saved, fresh, strict=True):
        for name in ("rK", "V"):
            assert actual[name].shape[1] == offset
            torch.testing.assert_close(actual[name], reference[name][:, :offset], rtol=0, atol=0)
    resumed = forward_rows(network, new_rows, cos, sin, saved, offset)
    torch.testing.assert_close(resumed, expected[offset:], rtol=0, atol=0)
    reply = greedy(network, resumed, cos, sin, saved, prompt.numel())
    reference_reply = model.generate(network, prompt, GENERATED, max_rows)
    torch.testing.assert_close(reply, reference_reply, rtol=0, atol=0)
    other_prompt = torch.randint(cfg.V, (offset,), generator=rng)
    other = [{} for _ in network.layers]
    forward_rows(network, other_prompt, cos, sin, other, 0)
    other_logits = forward_rows(network, new_rows, cos, sin, other, offset)
    changed_scores = int(torch.count_nonzero(other_logits != resumed))
    assert changed_scores > 0, "fixture must distinguish the other session's cache"


def test_qwen3_two_turn_reference():
    # Reference-model lookup tables are process-global, so isolate CPU mode from GPU tests.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    subprocess.run(
        [sys.executable, "-m", "tests.test_session_reference"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
