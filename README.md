# Sable

## zk-Sable (release 2.0.0)

zk-Sable adds per-client zero-knowledge proofs to Sable. A server proves one batch of B sequences with a
Sable main proof (117 to 540 MiB), then compresses it by recursion into one proof per client of about
0.8 MiB. Each client's proof shows that its own reply is what the committed model computes on its own
prompt. It reveals nothing about the other sequences of the batch, the execution trace or the main proof
beyond what its public input determines, so the main proof, which opens the weight commitment, stays with
the server. A client verifies its proof in about 1 s on a CPU.

The recursion runs in Sable's own proof system. Layer 1 proves that the main verifier accepts the main
proof, and layer 2 proves that layer 1's verifier accepts; both commit and hash with Poseidon2 over
KoalaBear, so that the next layer can check them cheaply. The final layer proves layer 2's verifier for
one client in zero knowledge (random padding rows, LogUp with committed fractions, a Libra-masked
sumcheck and a hiding commitment). No circuit verifies the final layer, so it hashes with BLAKE3, and its
zero knowledge does not depend on Poseidon2. The design notes and soundness reviews of the recursion are
in [`docs/zk/`](docs/zk/).

paper: paper/zk-sable.pdf

### Results

All numbers are from the zk-Sable paper (one NVIDIA RTX PRO 6000 Blackwell GPU, 96 GB). The main proofs
here use Poseidon2 for their transcript and commitments, which costs the main prover 9.5 to 19.2% over the
BLAKE3 proofs of the Sable 1.0.0 table below.

- **Main proof:** 99 to 713 s.
- **Recursion:** adds a median of 17 to 32% to the main proof's time (27 to 125 s per proof).
- **Client proof:** about 0.8 MiB (819 to 858 KiB), verifies in about 1 s (0.95 to 1.08 s) with the
  Python verifier.

Per configuration (seconds; medians of three consecutive runs on one saved main proof in a warm process;
the final layer covers all B clients):

| Model | Shape | Main proof | Recursion (median) | Pipeline | Over main | Per sequence |
|---|---|---|---|---|---|---|
| Qwen2.5-32B | 1 x 4K | 109.5 | 35 | 144 | 1.32 | 144 |
| | 2 x 4K | 172.2 | 39 | 211 | 1.22 | 105 |
| | 4 x 4K | 284.9 | 69 | 354 | 1.24 | 88 |
| | 1 x 16K | 461.7 | 89 | 551 | 1.19 | 551 |
| Qwen3-32B | 1 x 4K | 143.0 | 40 | 183 | 1.28 | 183 |
| | 2 x 4K | 214.4 | 50 | 264 | 1.23 | 132 |
| | 4 x 4K | 380.4 | 76 | 457 | 1.20 | 114 |
| | 1 x 16K | 712.6 | 125 | 837 | 1.17 | 837 |
| Qwen3-30B-A3B | 1 x 4K | 98.9 | 27 | 126 | 1.27 | 126 |
| | 2 x 4K | 131.7 | 36 | 168 | 1.27 | 84 |
| | 4 x 4K | 198.2 | 49 | 247 | 1.25 | 62 |
| | 1 x 16K | 292.9 | 54 | 347 | 1.18 | 347 |

These are per-proof costs. The one-time costs per model and shape (recording layer 1, preparing the shape,
setting up the verification keys) are reported separately in the paper. The logs of the measured runs and
the scripts that produced them are in [`results/zk-campaigns/`](results/zk-campaigns/).

The main-proof times were measured before the final 2.0.0 code merge. The current prover, timed again at all
twelve configurations, is within 5% of the listed times (Qwen3-32B at 4 x 4K was repeated after a first run that
was 14% slower). The recursion was not timed again.

The current code has a new code identity. Caches and keys recorded with release 2.0.0 (layer-1 records, shape
preparations, verification keys) are refused and must be made again. The prover changes since 2.0.0 were checked
for GLM-5.3-Flash on a tiny model only, where the proofs are byte-identical. A full-size GLM-5.3-Flash proof was
not repeated.

### Running the recursion pipeline

The pipeline starts from a main proof saved with Poseidon2:

    export ZK_HASH=poseidon2
    BENCH_SAVE=/data/proof_1x4096 python -m scripts.bench_e2e 1 4096 rand:0:3:verify

1. Record layer 1, once per model and shape. This traces the main verifier on the saved proof and keeps
   the layer-1 structure in a cache file:

       python -m scripts.layer1_cached record /data/proof_1x4096 /data/cache_1x4096.pkl

2. Prepare the shape and prove layer 1 alone (optional; this also checks the cache). `ZK_L1PREP` keeps the
   shape's layer-1 preparation for later proofs:

       ZK_L1GPU=1 ZK_L1PREP=/data/prep_1x4096 \
         python -m scripts.layer1_cached prove /data/proof_1x4096 /data/cache_1x4096.pkl /data/store

3. Run the full recursion for one main proof: layer 1, layer 2 and the zero-knowledge final layer for every
   client of the batch, with the final verification of each client's proof:

       ZK_L1GPU=1 ZK_L1RESIDENT=1 ZK_L1PREP=/data/prep_1x4096 ZK_OUTPREP=/data/outprep_1x4096 \
         ZK_L1STORE=/data/store python -m scripts.outer_cached \
         /data/proof_1x4096 /data/cache_1x4096.pkl /data/run_1x4096 3 zk

   The output directory holds `layer1.proof`, `layer2.proof` and one `layer3.<client>.proof` per client.
   Any main proof of the same model and shape can be proved with the same cache and preparations; the
   first proof of a shape also prepares the outer layers in `ZK_OUTPREP`.

The script that ran these steps for the paper's measurements is `results/zk-campaigns/q18/bin/job.sh`.

### GLM-5.3-Flash

The GLM pipeline runs on eight GPUs and needs the `glm` extra (`pip install -e .[eval,glm]`). Its code is in
`zk/glm*.py`, `zk/recur_glm/`, the `scripts/*_glm.py` copies of the scripts above and the `scripts_glm_*.py`
modules at the top level (model loading, WikiText-2 tokens, accuracy and perplexity). `scripts/glmserve.py`
proves requests end to end at one shape and documents its arguments. The checkpoint directory is read from
`SABLE_GLM_REF_MODEL` (default `models/GLM-5.3-Flash`). The calibration stream and the prompts are WikiText-2
tokens of the dataset revision used in the measured runs, fetched once into the Hugging Face cache or read
from `SABLE_WIKI_PARQUET`.
The forked transcripts and parameters of the GLM proofs are in [`docs/zk/glm-forks.md`](docs/zk/glm-forks.md),
and the measured runs in [`results/zk-campaigns/glm/`](results/zk-campaigns/glm/).

### Known issues

- **GLM-5.3-Flash refuses some non-text inputs.** Two were found at 1x4K. For 4,096 uniformly random token
  ids, a wrap-free bound check in the first linear-attention (KDA) layer stops the main prover (decay-logit
  shift 23 against a bound of 18). For one common token (" the") repeated 4,096 times, a quantization
  exponent in a latent-attention (MLA) layer exceeds its range. A repeated rare token, a cycle of 16 common
  words, a Python source file and the WikiText-2 windows are provable, with a margin of 4 on the tightest KDA
  check. The refusals come before any proof is made, so soundness is unaffected. The Qwen pipeline has
  neither layer type.
- **Cold starts on the eight-GPU machine.** The first proofs in a freshly created worktree failed the
  prover's own consistency checks under load and passed when rerun (completeness only: the verifier rejects
  such proofs). Run one warm-up proof after creating a worktree.

---

The rest of this README describes Sable 1.0.0, on which zk-Sable is built.


Sable (Small-field Argument for Bit-exact LLM Execution) proves that a language model with committed
weights produced a given reply to a given prompt, bit for bit. A client that receives the reply and the
proof can check, without the GPU that ran the model, that every token of the reply, including where it
stopped, is what the committed model computes.

Sable has two parts:

- **F_O, an exact integer version of the model.** Every rounding, normalization, softmax and sampling
  decision is an integer operation fixed by its inputs, so the model has exactly one output for each input
  and every GPU computes the same one.
- **A proof system for F_O.** It is built on sumcheck and LogUp-GKR lookups over the 31-bit KoalaBear field
  (p = 2^31 - 2^24 + 1), with a hash-based polynomial commitment (rate-1/2 Reed-Solomon code, BLAKE3
  Merkle trees and a BaseFold opening over F_p^8). Its constraints provably never wrap modulo p, and its
  prover streams the model layer by layer on a single GPU.

The paper in [`paper/`](paper/) (`paper/sable.pdf`) describes the integer function, the constraint system,
the protocol and its soundness analysis, the GPU prover and the measurements in full.

## Results

All numbers are for one NVIDIA RTX PRO 6000 Blackwell GPU (96 GB). Each proof covers the whole prompt and
16 generated tokens, and the cost depends on the total length.

| Model | 1 x 4,096 tokens | 4 x 4,096 tokens | 1 x 16,384 tokens |
|---|---|---|---|
| Qwen2.5-32B-Instruct (64 layers) | 92.5 s, 135 MiB | 253.1 s, 239 MiB | 397.5 s, 346 MiB |
| Qwen3-32B (64 layers, QK-norm) | 121.8 s, 165 MiB | 485.7 s, 298 MiB | 668.7 s, 477 MiB |
| Qwen3-30B-A3B (48 layers, 128 experts, 8 per token) | 84.7 s, 106 MiB | 181.9 s, 153 MiB | 265.7 s, 220 MiB |

Each entry gives the proving time (mean of three runs after a warm-up) and the proof size.

- **Verification** takes 19 to 56 s on a single CPU core, with no GPU.
- **Soundness error** is 2^-103 per round in the random-oracle model, with proven proximity bounds and a
  30-bit proof of work.
- **Cost.** A proof takes about 41 to 50 times as long as computing the same tokens with the serving engine
  for F_O in this repository. For a 4,096-token request on Qwen2.5-32B that comes to about 6.4 cents at
  public GPU prices.

Exactness costs some accuracy against the BF16 checkpoint:

| Model | Variant | WikiText-2 perplexity | MMLU | GSM8K |
|---|---|---|---|---|
| Qwen2.5-32B-Instruct | BF16 / F_O | 5.151 / 5.580 | 83.2% / 81.8% | 88.6% / 88.0% |
| Qwen3-32B | BF16 / F_O | 7.444 / 7.933 | 81.8% / 80.4% | 93.9% / 92.2% |
| Qwen3-30B-A3B | BF16 / F_O | 8.455 / 8.618 | 79.6% / 78.0% | 92.7% / 91.4% |

The evaluations use these sets:

- **WikiText-2:** the full test split.
- **MMLU:** all 14,042 questions, 5-shot.
- **GSM8K:** all 1,319 problems, 8-shot and greedy, with replies of up to 256 tokens for Qwen2.5 and 1,024
  for Qwen3.

The paper also compares F_O with FP8 and SmoothQuant INT8, attributes the loss to individual integer steps,
and measures where F_O is undefined.

## What a proof states

A statement is `(C_W, policy, (x_b, y_b) for b < B, n_c)`, with these parts:

- `C_W`, the commitment to the model's weights;
- a public policy: temperature, stop set, maximum output length, context bound, and tokenizer and template
  digests;
- `B` prompts `x_b` of equal length, with their generated replies `y_b`;
- a client nonce `n_c`.

The proof shows that each `y_b` is the autoregressive output of F_O with the committed weights on `x_b`,
including the stopping rule. Decoding is greedy, or samples at a positive temperature from a seed derived
from the nonce, the commitment, the prompts and the policy, so the server cannot choose the randomness.

`C_W` is a Merkle root over the quantized weights. Anyone can recompute it from the public checkpoint with
the deterministic quantization program in `scripts/quantize.py`.

## Limitations

- **Not zero-knowledge.** A proof reveals evaluations of the trace at random positions, and about 2 x 10^4
  proofs together reveal the weights. The system as released is meant for open-weight models and for
  verifiers entitled to see the prompts in a batch.
- **Large proofs.** Proofs are 100 to 500 MiB, which suits auditors more than every client. Compressing them
  by proving the verifier recursively is future work; `zk/recur/` holds its first component, a BLAKE3
  circuit.
- **Accuracy.** F_O is a different function from the BF16 model, and loses some accuracy against it (see
  the table above).
- **One GPU size.** The prover targets one large GPU. The measured shapes fit in 96 GB, and larger batches
  or contexts run out of memory.

## Requirements

- **GPU.** An NVIDIA GPU. Sable is developed and measured on an RTX PRO 6000 Blackwell (sm_120). Kernels
  compile for the current device (`SABLE_CUDA_ARCH` overrides this); other architectures are untested.
  Full-model proofs use 18 to 82 GB of GPU memory and 72 to 175 GB of host memory, depending on the model
  and shape.
- **System.** Linux, a CUDA 13 driver, and a host C++ compiler (`g++`) for the verifier core and the
  transcript hash.
- **Python.** Python 3.12 or later, with PyTorch (CUDA build), CuPy (`cupy-cuda13x`), NumPy, blake3,
  mpmath and ninja. `requirements.txt` pins the exact environment of the paper's measurements.

## Install

    python -m venv .venv && . .venv/bin/activate
    pip install -e .            # the zk package (prover and verifier)
    pip install -e .[eval]      # plus transformers, datasets, ... for scripts/ (quantization, accuracy)
    pip install -e .[dev]       # plus pytest and ruff

Run all commands from the repository root.

## Quickstart

Prove and verify a tiny random two-layer model; no checkpoint is needed:

    python -m tests.test_llm

Run the full test suite on tiny models, including forgery tests that must be rejected:

    pytest                      # or one process per file: python -m tests.<name>

See [RTX 5090 on WSL2](docs/hardware/rtx-5090-wsl2.md) for Sable 1.0.0 small-model validation.

## Proving a real model

1. Download a supported checkpoint, then quantize it into an F_O model file. The quantization is
   deterministic: two runs give bit-identical files.

       hf download Qwen/Qwen3-32B
       export SABLE_ARCH=Qwen/Qwen3-32B SABLE_FO_MODEL=/data/qwen3_32b_FO.pt
       python -m scripts.quantize

   Supported values of `SABLE_ARCH`: `Qwen/Qwen2.5-32B-Instruct` (the default), `Qwen/Qwen3-32B` and
   `Qwen/Qwen3-30B-A3B`.

2. Prove, verify and time. The prompt is random; the run makes a warm-up proof, then three timed proofs,
   and verifies the first one:

       BENCH_OUT=bench.jsonl BENCH_SAVE=/data/proof_1x4096 python -m scripts.bench_e2e 1 4096 rand:0:3:verify

   `BENCH_SAVE` writes the proof (`.proof`, in the byte format of `zk/proofio.py`) and the verifier's
   inputs (`.pkl`).

3. Verify the saved proof on the host, with no GPU:

       CUDA_VISIBLE_DEVICES= python -m scripts.verify_cpu /data/proof_1x4096

From Python, the steps are those of `scripts/bench_e2e.py`:

```python
import torch
from scripts import paths
from zk import model as mdl, llm, proofio

M = mdl.load_model(paths.fo_model(), layers_on="cpu")       # the F_O model
B, S, ngen = 1, 4096, 16
sh = llm.Shp(M.cfg, B, S, *llm.block_bits(M.cfg), ngen)     # proof shape
cw = llm.weights_digest(M, sh)                             # C_W, once per model release
policy, nonce = llm.Policy(theta=0), bytes(32)             # greedy; the client's nonce
prompt = torch.randint(0, M.cfg.V, (B, S))                  # tokens[:, :S - ngen + 1] is the prompt
tokens, targets = llm.decode(M, prompt.cuda(), ngen, policy)
msgs = llm.prove(M, sh, tokens, targets, C_W=cw, policy=policy, nc=nonce)
blob = proofio.dumps(msgs)                                   # the proof, as bytes
llm.verify(M, sh, tokens, targets, proofio.loads(blob), C_W=cw, policy=policy, nc=nonce)
```

The kernels are generated per shape and compiled on first use. With an empty cache, the first proof
spends about 25 minutes compiling. Compiled kernels are cached in `~/.cupy/kernel_cache` (or
`CUPY_CACHE_DIR`; several GB) and reused by later runs.

### Verify from a model registry bundle

The optional CPU entry point verifies a main proof using a trusted bundle in place of a full model
checkpoint. zk-Sable per-client proofs already verify without weights. A model publisher or auditor
can export the bundle offline from its own quantized checkpoint. Export uses CUDA to recompute the
commitments and prints the bundle's SHA-256 digest. The bundle records the transcript hash,
Merkle hash, commitment parameters and proof layout settings. Verification rejects a bundle
whose settings do not match the running process. Use the same settings when exporting the bundle,
generating the proof and verifying it. Bundles made before these fields were added must be re-exported.

```bash
python -m scripts.verify_cpu --export-bundle model_FO.pt registry.json --batch 1 --context 4096 --generated 16
```

The verifier pins the expected digest from the model release or independently rebuilds the bundle.
Build `expected.json` from the request and reply you want to verify. Each `tokens` row joins the prompt
with all but the final generated token. Each `targets` row contains the complete reply. The export
above expects one row with 4,081 prompt tokens and 16 generated tokens.

Save the token IDs from that request and reply as JSON arrays in `prompt_ids.json` and
`reply_ids.json`.

```python
import json
from pathlib import Path

prompt = json.loads(Path("prompt_ids.json").read_text())
reply = json.loads(Path("reply_ids.json").read_text())
if len(prompt) != 4081 or len(reply) != 16:
    raise ValueError("expected 4081 prompt tokens and 16 reply tokens")
statement = {"tokens": [prompt + reply[:-1]], "targets": [reply]}
Path("expected.json").write_text(json.dumps(statement), encoding="utf-8")
```

If the request used a nonzero client nonce, add `nonce` to the statement as a 32-byte hex value.
The `.proof` file uses the existing `zk.proofio` format.

```bash
CUDA_VISIBLE_DEVICES= python -m scripts.verify_cpu --verify-bundle registry.json reply.proof expected.json \
    --bundle-sha256 "$EXPECTED_REGISTRY_SHA256"
```

Version 1 bundles cover one dense model and proof shape with the default greedy policy, zero
transcript salt, and default commitment parameters. Batch size, context length, and generated length
must be powers of two. Context must be at least 128 tokens, and generated length cannot exceed it.
Verification runs on the host and uses the existing Python dependencies, including CuPy, and `g++`.
The existing local benchmark command can also verify proofs with a checkpoint.

## Reproducing the paper

| Paper section | Command |
|---|---|
| End-to-end proving (all three models) | `python -m scripts.bench_e2e B S rand:0:3[:verify]` with `SABLE_ARCH`, `SABLE_FO_MODEL` (`ZK_GRAPH=0` for Qwen3-32B at 4 x 4K and 16K) |
| Host verification | `python -m scripts.verify_cpu PREFIX` |
| Per-layer profiles | `python -m scripts.bench L B S 16 [verify]` (the first L layers) |
| Accuracy | `python -m scripts.acc {fo,bf16,fp8,sq8} {wiki,mmlu,gsm8k}` (`ACC_MAXTOK=0`: the whole WikiText-2 test split) |
| GSM8K for Qwen3 | `ACC_GEN=1024 ACC_SERVE=1 ACC_ANSWER_STOP=1 ACC_SMAX=2560 python -m scripts.acc VARIANT gsm8k` |
| Accuracy attribution | `python -m scripts.acc_attribution` (Qwen2.5), `python -m scripts.acc_attr3` (Qwen3), `python -m scripts.acc_summary` |
| Calibration ablation | `python -m scripts.quantize_calib OUT` |
| Where F_O is undefined | `python -m scripts.fo_domain_scan OUT.json` |
| Serving throughput | `python -m scripts.serve fofast B PROMPT GEN`; SGLang baselines: `scripts/serve_sglang.py` |
| BLAKE3 circuit | `python -m scripts.b3bench` |
| Cost model | `python costmodel/costmodel.py`, `python costmodel/costmodel_blackwell.py` |

Each script's docstring gives its options.

## Environment

| Variable | Meaning |
|---|---|
| `SABLE_ARCH` | the model, as its Hugging Face repository (default `Qwen/Qwen2.5-32B-Instruct`) |
| `SABLE_FO_MODEL` | the F_O model file (written by `scripts.quantize`, read by the other scripts) |
| `SABLE_HF_SNAPSHOT` | checkpoint directory. If unset, the checkpoint of `SABLE_ARCH` is looked up in the local Hugging Face cache (`HF_HOME`) and never downloaded implicitly |
| `SABLE_DATA` | optional cache root for the evaluation datasets (`$SABLE_DATA/datasets_<name>`) |
| `SABLE_CUDA_ARCH` | kernel target, for example `sm_120` (default: the current device) |
| `SABLE_BUILD_DIR` | build directory of the PyTorch extension (default `build/`) |
| `CUPY_CACHE_DIR` | NVRTC kernel cache (default `~/.cupy/kernel_cache`) |
| `ZK_GRAPH=0` | do not replay the middle layers from a captured CUDA graph (same proof, more time, less memory) |
| `ZK_DEVSESSION=0` | keep the prover's Fiat-Shamir transcript on the host (same proof, slower) |
| `ZK_NVTX=1`, `ZK_SCLOG=1`, `ZK_DOMT=1` | profiling: NVTX ranges, per-sumcheck and per-domain times |

The prover's other `ZK_*` switches select memory and performance trade-offs. Their defaults are the
configuration measured in the paper.

## Security notes

- **Exchanging proofs.** Use `zk.proofio` (`dumps` and `loads`), which parses a strict byte format and
  rejects malformed input. Some scripts and tests write pickles for local experiments; never unpickle data
  from an untrusted source.
- **The model registry entry.** This is the weight commitment `C_W`, the model configuration and the F_O
  constants. The verifier must get it from the model release, by recomputing it from the published
  checkpoint and quantization program, and never from the server whose proof it checks. `llm.verify`
  checks the statement and policy, then compares `C_W` and the digests of the fixed tables with these
  expected values before any sumcheck.
- **Batches.** A batch proof opens values of every sequence, so a batch should hold one client's sequences,
  or be verified only by a party entitled to see all of them.
- **Where F_O is undefined.** The honest prover raises `zk.model.WitnessError` there: for example, an
  activation shift outside its range. `scripts/fo_domain_scan.py` measures how often that happens; it never
  did on the paper's prompt sets.
- **No `python -O`.** Some checks are `assert` statements, so the package refuses to import under it.

## Layout

| Path | Contents |
|---|---|
| `zk/llm.py` | the protocol for a transformer: statement, policy, witness, per-layer steps, both prover passes, verifier |
| `zk/model.py` | the integer model F_O, its quantization and calibration |
| `zk/moe.py` | mixture-of-experts layers (router, top-k selection, experts) |
| `zk/evalfo.py`, `zk/fofast.py`, `zk/foattn.py` | evaluation and serving engines for F_O (exact, not part of the prover) |
| `zk/domain.py`, `zk/gkr.py`, `zk/logup.py`, `zk/sumcheck.py`, `zk/proto.py` | domains, LogUp-GKR, chunked lookups, sumchecks (kernels generated and compiled with NVRTC), protocol context |
| `zk/gpcs.py`, `zk/codec.py`, `zk/rs.py` | the polynomial commitment, encoding and Merkle trees |
| `zk/transcript.py`, `zk/devtr.py`, `zk/b3s.py` | the Fiat-Shamir transcript, on the host and resident on the GPU |
| `zk/vcore.py`, `zk/cpuops.py` | the compiled host verifier core (`llm.verify(..., cpu=True)`) |
| `zk/proofio.py`, `zk/tables.py` | the proof byte format; the LogUp table |
| `zk/recur/` | the BLAKE3 circuit for a recursive verifier |
| `zk/cuda/` | CUDA and C++ sources |
| `tests/` | unit, end-to-end and forgery tests on tiny models |
| `scripts/` | quantization, benchmarks and accuracy (`scripts/paths.py` resolves the inputs) |
| `costmodel/` | the analytical cost model the prover is measured against |
| `docs/spec/calibration_corpus.txt` | the F_O calibration text, an early design specification of the system kept byte for byte (the quantizer uses its first 1,024 tokens) |
| `paper/sable.pdf` | the paper |

## Citation

    @misc{zksable2026,
      author = {Tomer Solberg},
      title  = {zk-Sable: Per-Client Zero-Knowledge Proofs of Batched, Bit-Exact LLM Inference with Open Weights},
      year   = {2026},
      note   = {\url{https://github.com/moonmath-ai/Sable}}
    }

    @misc{sable2026,
      author        = {Tomer Solberg},
      title         = {Sable: A Small-Field Sumcheck Argument for Bit-Exact Inference of Large Language Models},
      year          = {2026},
      eprint        = {2611.14083},
      archivePrefix = {arXiv},
      note          = {\url{https://github.com/moonmath-ai/Sable}}
    }

## Acknowledgements

We thank Omer Shlomovits, Miki Asa, Karthik Inbasekar and Suyash Bagad for useful discussions and comments.

## License

MIT (see `LICENSE`), copyright 2026 MoonMath.ai. Contact: research@moonmath.ai.
