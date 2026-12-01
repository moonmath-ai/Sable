# RTX 5090 on WSL2

These small-model tests were validated on Sable 1.0.0 (commit `3900bfd`). They do not cover the
2.0.0 zk-Sable pipelines, whose recursion at the paper shapes requires a 96 GB GPU.

Validation used an RTX 5090 (32 GB, `sm_120`), Ubuntu 24.04.4 on WSL2, NVIDIA Windows driver 617.14,
CUDA Toolkit 13.0, Python 3.12.3, PyTorch 2.14.1+cu130 and CuPy 14.2.0. Use the NVIDIA driver on
Windows and install CUDA Toolkit 13.0 inside WSL. See the [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).
Inside Ubuntu, install the host compiler, Python headers and virtual environment support.

```bash
sudo apt update
sudo apt install g++ python3-dev python3-venv
```

Check out commit `3900bfd`, then from the repository root in WSL, run the block below. Adjust
`CUDA_HOME` if the toolkit is installed elsewhere. Each invocation creates a separate virtual environment and cache directories under the
printed temporary path.

```bash
(
    set -e
    export CUDA_HOME=/usr/local/cuda-13.0
    export CUDA_PATH="$CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"

    run_dir=$(mktemp -d)
    printf 'Run directory: %s\n' "$run_dir"
    python3 -m venv "$run_dir/venv"
    . "$run_dir/venv/bin/activate"
    python -m pip install -c requirements.txt -e .

    export CUPY_CACHE_DIR="$run_dir/cupy"
    export SABLE_BUILD_DIR="$run_dir/sable-build"
    export MAX_JOBS=2
    unset ZK_GRAPH ZK_DEVSESSION ZK_HOSTTR IDENT_QKNORM IDENT_MOE SABLE_CUDA_ARCH

    for cache_state in cold cached; do
        printf '\nTwo-layer test (%s)\n' "$cache_state"
        python -u - <<'PY'
import torch
from tests.test_llm import main

main()
peak_gib = torch.cuda.max_memory_allocated() / 2**30
print(f"Peak PyTorch CUDA allocation: {peak_gib:.3f} GiB")
PY
    done

    python -u -m tests.test_identical
)
```

On revision `3900bfd`, the two-layer test verified the proof and rejected both modified outputs in
each run. The cold process started with empty CuPy and Sable build caches. The second process reused
both caches. The timings below are single runs and use the test's proving and verification timers.
Cold proving time includes any compilation during that phase. Peak allocation covers the full
two-layer test process and counts memory allocated through PyTorch's CUDA allocator.

| Cache state | Proving wall time | Verification wall time | Peak PyTorch CUDA allocation |
|---|---:|---:|---:|
| Cold | 490.9 s | 1.0 s | 8.982 GiB |
| Cached | 6.3 s | 1.1 s | 8.982 GiB |

The four-layer test verified the proofs and produced the same SHA-256 digest of the serialized proof
with default CUDA Graph replay, with graph replay disabled, and with the sumcheck transcript on the host.
