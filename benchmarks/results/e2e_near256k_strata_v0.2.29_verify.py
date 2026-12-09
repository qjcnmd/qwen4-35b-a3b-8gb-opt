#!/usr/bin/env python3
"""Cross-file invariant verification for the audited llama.cpp engine (Turns 1-4).

Stdlib only. Reads the real sources under D:\llm\src\llama.cpp, asserts the 6
audited invariants, prints PASS/FAIL per check, and exits 0 only if all hold.
"""

import os
import sys

ROOT = r'D:\llm\src\llama.cpp'

# (check name, relative path, required substrings)
CHECKS = [
    ("1 moe-cache env vars + is_warm", "src/llama-moe-cache.cpp", [
        "LLAMA_MOE_CACHE_PIN_MAX_MIB",
        "LLAMA_MOE_CACHE_PREFILL_CPU_SHARE",
        "is_warm",
    ]),
    ("2 context env vars (LW/sparse/BF16/sched)", "src/llama-context.cpp", [
        "LLAMA_LAYERWISE_MIN_TOKENS",
        "LLAMA_SPARSE_UBATCH",
        "LLAMA_LAYER_INP_BF16",
        "LLAMA_SCHED_SKIP_EMPTY_CPU_MOE",
    ]),
    ("3 graph MoE reduce split", "src/llama-graph.cpp", [
        "LLAMA_MOE_REDUCE_SPLIT",
    ]),
    ("4 CUDA FA Q4_0 direct path", "ggml/src/ggml-cuda/fattn.cu", [
        "GGML_CUDA_FA_Q4_DIRECT",
    ]),
    ("5 CUDA indexer small tile + top-k CUB rows", None, [
        ("ggml/src/ggml-cuda/lightning-indexer.cu", "GGML_CUDA_INDEXER_SMALL_TILE"),
        ("ggml/src/ggml-cuda/top-k.cu",             "GGML_CUDA_TOP_K_CUB_MAX_ROWS"),
    ]),
    ("6 qwen4exp attn_mix + batch-copy async DMA", None, [
        ("src/models/qwen4exp.cpp",           "attn_mix"),
        ("ggml/src/ggml-cuda/batch-copy.cu",  "cudaMemcpyAsync"),
    ]),
]

_cache = {}


def read(rel):
    """Read a source file once, decoding leniently (sources are UTF-8/ASCII)."""
    if rel not in _cache:
        path = os.path.join(ROOT, rel)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            _cache[rel] = f.read()
    return _cache[rel]


def check(name, rel, needles):
    """Assert every needle is present; raise AssertionError with the missing list."""
    text = read(rel)
    missing = [n for n in needles if n not in text]
    assert not missing, "%s: missing %s" % (rel, ", ".join(missing))
    print("PASS: %s" % name)


def main():
    failures = 0
    for name, rel, needles in CHECKS:
        try:
            if rel is None:  # multi-file check
                for sub_rel, sub_needle in needles:
                    check("%s [%s]" % (name, sub_rel), sub_rel, [sub_needle])
            else:
                check(name, rel, needles)
        except (AssertionError, OSError) as exc:
            failures += 1
            print("FAIL: %s (%s)" % (name, exc))

    if failures:
        print("FAILED: %d invariant group(s) did not verify" % failures)
        return 1

    print("ALL_6_INVARIANTS_VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
