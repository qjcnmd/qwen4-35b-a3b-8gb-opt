#!/usr/bin/env python3
"""Verify the 6 cross-file invariants audited in Turns 1-4 (stdlib only)."""
import sys
from pathlib import Path

ROOT = r'D:\llm\src\llama.cpp'

# (check name, [(relative path, [required tokens]), ...])
CHECKS = [
    ("1 moe-cache pin/prefill env + is_warm",
     [("src/llama-moe-cache.cpp",
       ["LLAMA_MOE_CACHE_PIN_MAX_MIB", "LLAMA_MOE_CACHE_PREFILL_CPU_SHARE", "is_warm"])]),
    ("2 context layerwise/sparse/bf16/skip-empty-cpu env",
     [("src/llama-context.cpp",
       ["LLAMA_LAYERWISE_MIN_TOKENS", "LLAMA_SPARSE_UBATCH",
        "LLAMA_LAYER_INP_BF16", "LLAMA_SCHED_SKIP_EMPTY_CPU_MOE"])]),
    ("3 graph MoE reduce split",
     [("src/llama-graph.cpp", ["LLAMA_MOE_REDUCE_SPLIT"])]),
    ("4 CUDA flash-attn Q4 direct",
     [("ggml/src/ggml-cuda/fattn.cu", ["GGML_CUDA_FA_Q4_DIRECT"])]),
    ("5 indexer small tile + top-k CUB rows",
     [("ggml/src/ggml-cuda/lightning-indexer.cu", ["GGML_CUDA_INDEXER_SMALL_TILE"]),
      ("ggml/src/ggml-cuda/top-k.cu",             ["GGML_CUDA_TOP_K_CUB_MAX_ROWS"])]),
    ("6 qwen4exp attn_mix + batch-copy cudaMemcpyAsync",
     [("src/models/qwen4exp.cpp",              ["attn_mix"]),
      ("ggml/src/ggml-cuda/batch-copy.cu",     ["cudaMemcpyAsync"])]),
]

_cache = {}


def read(rel):
    if rel not in _cache:
        path = Path(ROOT) / Path(*rel.split("/"))
        _cache[rel] = path.read_text(encoding="utf-8", errors="replace")
    return _cache[rel]


def main():
    failed = []
    for name, parts in CHECKS:
        missing = []
        try:
            for rel, tokens in parts:
                text = read(rel)
                missing += [t for t in tokens if t not in text]
        except OSError as exc:
            missing.append(f"<unreadable: {exc}>")
        assert not missing, f"missing {missing}"
        print(f"PASS: {name}")

    if failed:
        print("FAILED_INVARIANTS")
        return 1
    print("ALL_6_INVARIANTS_VERIFIED")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"FAIL: {exc}")
        sys.exit(1)
