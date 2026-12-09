#!/usr/bin/env python3
"""Cross-file invariant verification for the audited llama.cpp engine (Turns 1-4).

Stdlib only. Exits 0 when all 6 invariants hold, non-zero otherwise.
"""

import os
import sys

ROOT = r'D:\llm\src\llama.cpp'

# (check name, [(relative path, [required symbols]), ...])
CHECKS = [
    ("moe-cache pin/prefill env + is_warm", [
        (r'src\llama-moe-cache.cpp',
         ["LLAMA_MOE_CACHE_PIN_MAX_MIB", "LLAMA_MOE_CACHE_PREFILL_CPU_SHARE", "is_warm"]),
    ]),
    ("context layerwise/sparse/bf16/sched env", [
        (r'src\llama-context.cpp',
         ["LLAMA_LAYERWISE_MIN_TOKENS", "LLAMA_SPARSE_UBATCH",
          "LLAMA_LAYER_INP_BF16", "LLAMA_SCHED_SKIP_EMPTY_CPU_MOE"]),
    ]),
    ("graph MoE reduce split", [
        (r'src\llama-graph.cpp', ["LLAMA_MOE_REDUCE_SPLIT"]),
    ]),
    ("CUDA FA direct Q4_0", [
        (r'ggml\src\ggml-cuda\fattn.cu', ["GGML_CUDA_FA_Q4_DIRECT"]),
    ]),
    ("CUDA indexer small tile + top-k CUB rows", [
        (r'ggml\src\ggml-cuda\lightning-indexer.cu', ["GGML_CUDA_INDEXER_SMALL_TILE"]),
        (r'ggml\src\ggml-cuda\top-k.cu',             ["GGML_CUDA_TOP_K_CUB_MAX_ROWS"]),
    ]),
    ("qwen4exp attn_mix + batch-copy async DMA", [
        (r'src\models\qwen4exp.cpp',            ["attn_mix"]),
        (r'ggml\src\ggml-cuda\batch-copy.cu',   ["cudaMemcpyAsync"]),
    ]),
]


def read(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        return f.read()


def main():
    failed = []
    for name, files in CHECKS:
        missing = []
        for rel, needles in files:
            path = os.path.join(ROOT, rel)
            try:
                text = read(path)
            except OSError as exc:
                missing.append(f"{rel} unreadable ({exc.strerror or exc})")
                continue
            if not text:
                missing.append(f"{rel} is empty")
                continue
            missing.extend(f"{rel}:{n}" for n in needles if n not in text)

        if missing:
            print(f"FAIL: {name} -> " + ", ".join(missing))
            failed.append(name)
        else:
            print(f"PASS: {name}")

    if failed:
        print(f"FAILED: {len(failed)}/{len(CHECKS)} checks: " + ", ".join(failed))
        return 1

    print("ALL_6_INVARIANTS_VERIFIED")
    return 0


if __name__ == '__main__':
    sys.exit(main())
