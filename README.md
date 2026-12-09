# Qwen4-35B-A3B (256K) on 8 GB VRAM + 16 GB RAM (Windows 11)

<p align="center">
  <strong>English</strong> | <a href="README_ZH.md">简体中文</a>
</p>

> System-level inference optimization and roofline characterization for **Qwen4-35B-A3B** (`GSQ-RCO IQ3_XXS`, retaining **99.6%** of BF16 capability; full **256K context `-c 262144`**, native lossless **BF16 CPU vision `mmproj`** at `0 MiB` VRAM, **`xhigh` reasoning**, and strictly lossless **DFlash-2 MXFP4** speculative decoding) on a consumer **Windows 11 laptop (RTX 4060 Laptop 8 GB VRAM + Ryzen 7 7840H 8C/16T + 16 GB DDR5-5600 + 1 TB NVMe)**.

---

## 1. Results at a Glance (Baselines vs Optimized Build)

> **Benchmark Methodology**: Every measurement below was captured on the exact same laptop (AC power, 100% idle CPU), the exact same `GSQ-RCO IQ3_XXS` GGUF weights, and the exact same deterministic scripts ([`benchmarks/run_bench.py`](benchmarks/run_bench.py) and [`benchmarks/run_near256k_replay.py`](benchmarks/run_near256k_replay.py)). Every number links directly to its unmodified raw JSON in `benchmarks/results/`. Hard gates across all runs: **peak VRAM `<= 7,650 MiB`**, **exact `temp=0` token parity**, **`0` CUDA / `nvlddmkm 153` errors**, and **`0 MiB` post-exit VRAM**.

### 1.1 Standardized Benchmark Suite (`-c 262144`, `xhigh`, Official 2026-12-08/09 Baselines vs Optimized)

| Workload / Metric | Official Stock `llama.cpp b13075` bare *(strongest stock)* | Official Stock `llama.cpp b13075` + DFlash-2 (`c2000`) | Official `Strata v0.2.29 / 0.1.77` (`256K kv-grow+MTP`) | **Optimized Build** (`patches/qwen4-zen4-full.patch`) | Raw JSON |
|---|---|---|---|---|---|
| **Cold Boot / Peak VRAM** | `13.9s` / `5,027 MiB` *(+DFl2 c0: `5,341`)* | `12.4s` / `7,369 MiB` *(+MTP: `7,755` FAIL)* | `48.8s` / `6,539 MiB` *(requires +17 GB repack)* | **`10.6–11.7s` / `7,495 MiB`** *(idle `7,271`, E2E `7,429–7,433` `<7,500` DWM cliff)* | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [dfl2](benchmarks/results/baseline_stock_b13075_dflash2_c2000.json) / [mtp](benchmarks/results/baseline_stock_b13075_mtp.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **CRT Math (`temp=0`)** | PASS `16.48 t/s` (`25.84s` TTFT) | PASS `18.62 t/s` (`6.69s`) | PASS `36.50 t/s` (`4.34s`) | **PASS `89.35 t/s` (`4.81s`, 5.4× Stock / 2.4× Strata)** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **10K Cold Prefill / Decode** | `44.92s` (`248.1 t/s`) / `16.76 t/s` | `74.27s` (`149.6 t/s`) / `10.94 t/s` | `15.98s` (`693.0 t/s`) / `22.10 t/s` | **`9.41s` (`1,184.7 t/s`, 4.8× Stock) / `57.33 t/s`** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **30K Cold Prefill / Decode** | `103.97s` (`290.3 t/s`) / `15.68 t/s` | `199.15s` (`151.3 t/s`) / `10.29 t/s` | `29.19s` (`1,114.6 t/s`) / `26.00 t/s` | **`23.05s` (`1,309.4 t/s`, 4.5× Stock) / `40.76 t/s`** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **8K Warm TTFT (`21 / 33 / 134 / 524 / 2055` tok)** | `0.90 / 1.25 / 2.22 / 6.38 / 9.14s` | `1.32 / 1.63 / 3.19 / 3.82 / 13.61s` | `0.74 / 0.98 / 1.37 / 2.03 / 3.08s` | **`0.43 / 0.47 / 1.46 / 2.67 / 3.50s`** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **Tool-Call Key Reorder Rollback TTFT / Decode** | `1.52s` / `17.72 t/s` (`99.6%`) | `2.64s` / `13.17 t/s` (`99.6%`) | `3.38s` / `25.30 t/s` (`92.1%`) | **`0.51s` (6.6× Strata) / `72.11 t/s` (4.1× Stock / 2.9× Strata)** *(T1 `71.59 t/s`)* | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **12K Coding Decode (`xhigh temp=1.0` / `temp=0`)** | `16.81 t/s` (`229.5` pp) / `17.95 t/s` | `12.81 t/s` (`145.4` pp) / `11.77 t/s` | `28.50 t/s` (`688.6` pp) / `32.80 t/s` | **`55.99 t/s` (`1,250.4` pp, `42.2 ms/st`) / `55.40 t/s` (`0.60s` TTFT)** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **5-Turn Agentic Session (`10K -> 50K`)** | *(30K single turn already 104s)* | *(30K single turn already 199s)* | — | **`10.02s` avg TTFT / `60.48 t/s` weighted** *(mean `63.37`, **T2 `80.21`**, **T5 `78.60 t/s`**)* | [opt](benchmarks/results/optimized_full_suite.json) |
| **100K Needle-in-a-Haystack Prefill / Decode** | *(est. >400s pp)* | *(est. >650s pp)* | PASS `93.4s` (`1,159.6`) / `21.30 t/s` | **PASS `87.0s` (`1,154.9 t/s`) / `39.00 t/s` (1.83× Strata)** | [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **200K Needle-in-a-Haystack Prefill / Decode** | — | — | — | **PASS `211.3s` (`952.2 t/s`) / `45.26 t/s`** | [opt](benchmarks/results/optimized_full_suite.json) |
| **Multimodal Vision `/v1/messages` SSE (0 VRAM)** | PASS `12.76s` / `18.71s` (`0 MiB` Δ) | PASS `7.79s` / `18.84s` (`0 MiB` Δ) | PASS `7.48s` / `15.16s` (`0 MiB` Δ) | **PASS `5.53s` / `6.98s` (2.7× Stock / 2.2× Strata, `0 MiB` Δ)** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **Quality Parity (`temp=0` vs Stock Golden)** | **Golden (`101/101`)** | `101/101`, `KL=6.6e-4` | CRT PASS | **`101/101` (`100%`, `KL=8.2e-4`)**; prod mix `KL=3.4e-4` | [golden](benchmarks/results/golden_stock_b13075.json) / [parity](benchmarks/results/optimized_parity_101_cpu100.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **WDDM `nvlddmkm 153` / Post-Exit VRAM** | `0` / `0 MiB` | `0` / `0 MiB` | `0` / `0 MiB` | **`0` / `0 MiB`** *(10-turn checkpoint stress PASS)* | [opt](benchmarks/results/optimized_full_suite.json) |

> **Honest Tradeoffs — Where Unmodified Engines Still Hold Advantages**:
> - **Official `Strata v0.2.29 / 0.1.77`**: Keeps peak VRAM lower (`6,539–6,991 MiB`) via `--kv-grow`, edges out medium-delta warm TTFT (`524–2,055` tok: `2.03–3.08s` vs `2.67–3.50s`) and `375`-tok TTFT at `227K`, and ships prebuilt binaries. The tradeoff is `~17 GB` of extra repacked disk storage, `~49–54s` cold boot (vs `11s`), and an 8 GiB host-RAM floor that leaves `0.00 GiB` resident host experts on 16 GB Windows (streaming `114.8 MB/step` from SSD), trailing significantly in decode and prefill throughput.
> - **Official Stock `llama.cpp b13075` bare**: Uses only `4,965–5,027 MiB` VRAM and completes near-256K cleanly out of the box, but requires `26.84 min` for the 6-turn codebase audit (vs `6.96 min`). Enabling `+DFlash-2` ([c2000](benchmarks/results/baseline_stock_b13075_dflash2_c2000.json) / [c0](benchmarks/results/baseline_stock_b13075_dflash2_c0.json)) or `+MTP` ([mtp](benchmarks/results/baseline_stock_b13075_mtp.json)) on unmodified `b13075` actually **underperforms bare** (`9.86–12.81` vs `16.81 t/s`) due to missing `PR #33695` and uncoordinated 8 GB/16 GB memory thrashing.

---

## 2. Test Environment & Reproducibility Manifest

### 2.1 Hardware & Platform Constraints

| Component | Specification | Measured Physical Limit / Constraint |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace, `sm_89`, 24 SMs) | **8 GB GDDR6 (`7,956 MiB` usable, `256 GB/s` peak BW)**; Windows 11 DWM non-paging cliff at **`~7,500 MiB`**, hard gate **`<= 7,650 MiB`** |
| **PCIe Bus** | PCIe Gen4 x8 | Pinned DMA peak `~13.4 GB/s`; unpinned synchronous copy `~2–3 GB/s` |
| **CPU** | AMD Ryzen 7 7840H (Zen 4, 8C / 16T, AVX-512 + VNNI + BF16) | Physical cores `-t 8 -C 0x5555` beat SMT `-t 12/16`; quantized CPU MoE limited by effective DDR5 BW (`~20–25 GB/s`) |
| **System RAM** | 16 GB DDR5-5600 (`2 × 8 GB Samsung M425R1GB4BB0-CWMOD`) | `15,554 MiB` visible; **Windows WDDM resident pinned-RAM crash cliff at `~40–41%` (`~6,336 MiB`)**, hard cap `5,200 MiB` (`36%`) with `>= 2,048 MiB` Standby margin |
| **Storage** | 1 TB NVMe SSD (`UMIS RPEYJ1T24MKN2QWY`) | 8-thread Direct I/O `~1.9–2.36 GB/s` (serves 38.15 GiB N-gram table & unpinned experts) |
| **OS & Driver** | Windows 11 Home 26300 / NVIDIA Driver `610.74` (WDDM) | Hard stability gate: `nvlddmkm Event ID 153 == 0` |

### 2.2 Software & Toolchain Versions

| Component | Version / Commit | Key Build / Run Notes |
|---|---|---|
| **Patch Base** | `ggml-org/llama.cpp` `b13056` (`aa16847d7c49c1094d076dc8e1cdd2413b485a98`, 2026-12-07) | Full unified diff in [`patches/qwen4-zen4-full.patch`](patches/qwen4-zen4-full.patch) (63 files) |
| **Stock `llama.cpp` Baseline** | `ggml-org/llama.cpp` `b13075` (`c0bdc415`, 2026-12-08, Win CUDA 12.4) | Official unmodified release binary |
| **Stock `Strata` Baseline** | `Niko1221/Strata` `v0.2.29` / `strata-q4-lite-0.1.77` (2026-12-08) | Official unmodified release binary |
| **Host Compiler** | MSYS2 UCRT64 GCC `16.2.0` + CMake `4.4.3` + Ninja | Must pass **`-DGGML_OPENMP=OFF`** (`ON` causes 2× slowdown), `-O3 -march=znver4 -mtune=znver4` |
| **CUDA Toolchain** | MSVC BuildTools + NVIDIA CUDA `12.8.93` + **CCCL `3.4.3`** (header-only) | `-DCMAKE_CUDA_ARCHITECTURES=89` + native `Q4_0` MMA FA + `cub::DeviceTopK` |

### 2.3 Model Files & SHA-256 Checksums

> **Architecture — Qwen4-35B-A3B**: 40 hybrid layers (30 Gated DeltaNet recurrent layers + 10 QSA sparse GQA attention layers, `DKQ=DV=256`, `n_head=16 / n_head_kv=2`, Indexer `N_HEAD=4, top_k=2048`), 256 MoE experts/layer (Top-8 + shared expert), plus a 20.5B BF16 Per-Layer N-gram table (`38.15 GiB`, on-demand NVMe).

| Role | Filename | Size | SHA-256 |
|---|---|---|---|
| **Main Weights (Shard 1/2)** | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | `14.47 GiB` | `187F5736FDBB6E5A9446AC3B84F3F161A5C031FB29EBD0D413D62B7ED3D5457D` |
| **BF16 N-gram Table (Shard 2/2)** | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` | `38.15 GiB` | `7ACAC59CC1BC60D702B85CB99BEE81F9912A011B91E6051F836AF5D45F70AD49` |
| **Lossless Speculative Draft** | `dflash2-Qwen4-35B-A3B-MXFP4.gguf` | `211.0 MiB` | `98F618F2A6A0483F091BF52C821AF20CECCA4F6077B85152C9FC5141F96DFF68` |
| **Vision Encoder (CPU BF16)** | `mmproj-Qwen4-35B-A3B-BF16.gguf` | `861.0 MiB` | `93D26DB1C905EA7FE0635CD85FF7622C477B94DC5D6FBE3F9926A14AD123D69A` |

---

## 3. Five-Stage Optimization Architecture (Baseline to Hardware Roofline)

Fitting `14.47 GiB` active/MoE weights, `38.15 GiB` N-gram embeddings, `256K` KV/Indexer/recurrent state, and multimodal vision inside 8 GB VRAM + 16 GB RAM on Windows 11 WDDM requires systematically clearing five physical bottlenecks:

```mermaid
flowchart LR
    subgraph NVMe["NVMe SSD (Direct I/O ~2.2 GB/s)"]
        NGRAM["38.15 GiB BF16 N-gram\n(CPU on-demand, 0.24 ms/step)"]
        UNP["Unpinned MoE [UNP]\n(DIRECT_IO=2 prefill / Async Promote)"]
        MMPROJ["861 MiB mmproj-BF16\n(--no-mmproj-offload, 0 VRAM)"]
    end

    subgraph RAM["16 GB DDR5-5600 (WDDM Safe Pin <= 5,200 MiB, >= 2 GiB Margin)"]
        PIN["Whole-Layer Pinned MoE [PIN]\n(36% Hard Cap, PCIe Gen4 x8 ~13.4 GB/s)"]
        CKPT["Decode-Time GDN Checkpoints\n(Pageable Async D2H, 0 Extra Pin)"]
        CPU["Ryzen 7 7840H (8C Zen 4, -C 0x5555)\nAVX-512 Fused 4-Op MoE + Reduce + Quants"]
    end

    subgraph GPU["RTX 4060 Laptop 8 GB VRAM (Peak <= 7,495 MiB < 7,500 DWM Cliff)"]
        CACHE["Elastic GPU MoE Cache\n64K: 4,379 MiB | 131K: 3,926 MiB | 256K: 3,036 MiB"]
        LW["Zero-VRAM LW-2 Double Buffer\n(Borrows [PIN] Tail, 100% Overlap)"]
        KV["Elastic GPU KV + Indexer (Q4_0)\n64K: 450 | 131K: 900 | 256K: 1,800 MiB"]
        DRAFT["DFlash-2 MXFP4 (211 MiB + 40 MiB Ring)\nLossless Leviathan Rejection Sampling"]
    end

    NGRAM --> CPU
    MMPROJ --> CPU
    UNP -->|"DIRECT_IO=2"| LW
    UNP -->|"Bounded Async Promote (0.00 ms stall)"| CACHE
    PIN -->|"PCIe H2D"| LW
    PIN -->|"Warm Misses"| CPU
    CPU <-->|"Zero-Copy CUDA_Host"| GPU
    KV <-->|"Pure-GPU D2D Elastic Resize (KV+MoE=4,836 MiB)"| CACHE
    KV -->|"Pageable cudaMemcpyAsync"| CKPT
```

### Stage 1: Breaking the 8 GB VRAM Wall (`-634 MiB` Static + Pure-GPU Elastic `--kv-grow`)

1. **Native On-the-Fly `Q4_0 -> half2` MMA FlashAttention (`-514.03 MiB`)**: Stock `fattn.cu` allocates a `512 MiB` FP16 shadow dequantization buffer for 256K `Q4_0` KV (`CUDA0 compute buffer = 680.02 MiB`). `GGML_CUDA_FA_Q4_DIRECT=1` decodes `block_q4_0 -> half2` directly inside Tensor Core MMA tile loads (paired with 4 `DKQ=256` template instances and `PR #34075`), shrinking the compute buffer to **`165.99 MiB`** and cutting FA KV traffic by **3.56×**.
2. **SWA Ring-Window `layer_inp_dev` (`-120 MiB`)**: DFlash-2 only attends across a `2,048`-token sliding window. `LLAMA_LAYER_INP_RING=1` caps the 5-layer target feature buffer from `8,192` rows (`160 MiB`) to `2,048` rows (`40 MiB`).
3. **Pure-GPU In-Place Elastic `--kv-grow` ↔ Dynamic `llama_moe_cache` (`+1,281 MiB` MoE VRAM for `0–64K`)**:
   - Full-256K QSA KV (`1,440 MiB`) + Indexer KV (`360 MiB`) consumes **`1,800 MiB`** even when an active session uses `< 64K` tokens.
   - Keeping `cparams.n_ctx = 262144` invariant (RoPE/YaRN/API unchanged), the engine resizes KV + Indexer in lockstep on GPU via D2D prefix copy across **`64K -> 131K -> 256K -> 64K`**—using **`0` extra host RAM** and **`0` PCIe KV traffic**—releasing MoE VRAM before each D2D copy for zero transient VRAM spikes, and enforcing a uniform **`KV + MoE = 4,836 MiB`** invariant (`64 MiB` Win11 DWM cushion at every tier):

| Elastic Tier (`LLAMA_KV_GROW=1`) | KV + Indexer (`Q4_0`) | GPU MoE Cache | Reserve Micro-Batch | Idle / Peak VRAM |
|---|---:|---:|---:|---:|
| **`64K` Default (`0–64K`, zero resizes)** | `450 MiB` (`360+90`) | **`4,379 MiB`** *(+1,281 MiB)* | `512` | `7,271` / `7,407–7,469 MiB` |
| **`131K` Tier (`64K -> 131K`)** | `900 MiB` (`720+180`) | **`3,926 MiB`** *(+828 MiB)* | `256` | `7,253` / `<= 7,469 MiB` |
| **`256K` Full Tier (`131K -> 256K`)** | `1,800 MiB` (`1,440+360`) | **`3,036 MiB`** | `128` | `7,271` / `7,433–7,495 MiB` |

*(Note: Opt-in `--kv-offload-sparse` is also included for `>= 32 GB` RAM hosts, but stays disabled by default on 16 GB Windows because it cannibalizes the WDDM pinned-RAM budget and slows prefill by `-36% to -46%`; see [`EXPERIMENTS.md`](EXPERIMENTS.md).)*

### Stage 2: Eliminating Prefill I/O & Warm-Turn TTFT Cliffs

1. **Zero-Extra-VRAM Async Double-Buffered Layer-Wise Prefill (`LW-2` + `DIRECT_IO=2`)**: Standard ubatch prefill sweeps `~9–11.5 GiB` of MoE weights every 128–512 tokens (`149–290 t/s`). `LW-2` borrows the `[PIN]` tail of `--moe-cache-mib` (`0 MiB` extra VRAM) for `2 × 330 MiB` weight double-buffers + dynamic residual, while a dedicated background `llama_lw_uploader` thread overlaps 8-thread prefill-only Direct I/O (`DIRECT_IO=2`, preserving OS Standby cache for decode) and PCIe H2D 100% behind RTX 4060 compute—sweeping weights once per `8,192` tokens and pushing 10K/30K prefill to **`1,185–1,309 t/s` (4.5–4.8× Stock)**.
2. **Warm-Turn Sparse Fast Path (`moe_cache->is_warm()`)**: Stock `min_tokens=32` triggered a full-model `LW-2` sweep and wiped cached MoE groups on every `33–512`-token agentic tool follow-up (`~3.2s` TTFT floor). Gating `lw_min_tokens` (`768` at `<=64K`, `384` at `>=128K`) on `moe_cache->is_warm()` keeps fast `LW-2` on cold prompts while routing warm follow-ups through chained sparse micro-ubatches (`LLAMA_SPARSE_UBATCH=31`, `PREFILL_CPU_SHARE=1.0`) with zero cache wipe—cutting 8K warm TTFT to **`0.43–0.47s`** and tool-reorder rollback TTFT to **`0.51s`**.
3. **Decode-Time Recurrent Checkpoints (`LLAMA_DECODE_CKPT=1`)**: Automatically checkpoints the 71.5 MiB Gated DeltaNet recurrent state at `</think>`, `<tool_call>`, every `2,048` generated tokens, and turn end, preventing agent tool-argument key reordering from triggering 26K-token full rollbacks (`210s -> 0.51s`).

### Stage 3: GPU–CPU True Overlap & Ada `sm_89` / Zen 4 Kernels

1. **Windows WDDM Doorbell Flush + Bounded Zero-Stall Async `[UNP]` Promotion**:
   - `GGML_CUDA_WDDM_FLUSH=1` calls `cudaStreamQuery()` to ring the WDDM GPU submission doorbell immediately, overlapping GPU cache hits (`Split B`) with 8-core Zen 4 CPU misses (`Split C`, `+7.35%`) over Zero-Copy `CUDA_Host`.
   - `LLAMA_MOE_CACHE_ASYNC_PROMOTE=1` (bounded at `MAX_QUEUE=16`, `MAX_GROUP=4`) executes warm unpinned misses on CPU for the current step while a dedicated background CUDA copy stream promotes them into VRAM for the next step—eliminating synchronous `unpin_up` page-fault stalls from **`15.8 ms/step` (`292 ms` cold bursts) to `0.00 ms/step`**.
2. **12 Ada Lovelace (`sm_89`, 24-SM) CUDA Kernel Optimizations** (full inventory in [`patches/MANIFEST.md`](patches/MANIFEST.md)):
   - `GET_ROWS(kpool Q4_0) -> RESHAPE -> LIGHTNING_INDEXER` fusion (eliminates `293 MB` `F32` materialization/step) + `N_HEAD=4` FP16 Tensor Core `m16n8k16` MMA (**`3.86×`** 229K decode, **`2.74×`** prefill);
   - 24-SM 32-chunk vectorized sparse FA mask compaction (**`3.39×`** 224K decode, `bit_diff=0`);
   - L2-resident 3-pass `11+11+10`-bit fused radix Top-K (**`4.10×`** 229K prefill, **`2.17×`** decode, exact tie-breaking);
   - 9-op `dflash2_conv` fusion (`180 -> 20` launches/step, **`7.35×`**, `bit_diff=0`) + 4-slot `ctx_dft` `gf_res_prev` arena separation (`-0.30 ms/step`);
   - 24-SM Ada `MMQ-few` tuning (`hc_up Q8_0` **`1.68×`**, `IQ4_XS` at `ub=5`, native `MXFP4` Tensor Core, `IQ3_S` `ffn_down_exps` **`2.05×`**) + `MOE_SHORT_K_RPB=8` (`1.21–1.31×`); 30/30 GDN fusion (`PR #33868`).
3. **Zen 4 AVX-512 / VNNI Fused CPU MoE**:
   - Fuses `up + gate + swiglu + down + weighted reduction` (`7 -> 3` barriers, `8×` smaller H2D, `1.49×` faster) and skips empty CPU MoE splits (`0.000000` bit-exact);
   - Multi-column `_nc` AVX-512 VNNI kernels across all GSQ-RCO quant formats (`IQ2_XXS` `1.48×`, `IQ2_XS` `1.38×`, `Q4_K` `1.11×`, `IQ2_S/IQ3_XXS` `1.07×`, 45/45 `0.0` bit diff; keeps `IQ3_S` `g256` after microbench verified it outperforms scalar on Zen 4).
4. **Lossless Speculative Decoding**: `dflash2-MXFP4` (`--spec-draft-sampling probabilistic --spec-draft-n-max 4`, `+23.1%` over `Q4_0` and `+35%` over `Q8_0`) with `PR #33379` RNG preservation across rollbacks.

### Stage 4: Solving Windows 11 WDDM's Two Hidden Cliffs

1. **`batch-copy.cu:200` + `~6,336 MiB` Deferred Page-Locking Crash (`nvlddmkm 153`)**:
   - On 16 GB Windows 11 WDDM, resident host-pinned RAM hits a hard ceiling near `~40–41%` (`~6,336 MiB`). Unlike Linux, WDDM's `cudaHostRegister` **defers physical locking until first DMA transfer**, returning `cudaSuccess` past the ceiling and bypassing fallback checks—then crashing at `batch-copy.cu:200` (`cuMemcpyDtoHAsync_v2 -> CUDA_ERROR_OUT_OF_MEMORY + nvlddmkm 153`) when saving a `71.5 MiB` checkpoint.
   - **Fix**: Disable `batch-copy.cu` by default on `_WIN32` (falling back to pageable `cudaMemcpyAsync`, adding `0 MiB` pinned RAM and speeding checkpoints from `38–92 ms` to `25–31 ms`), enforce a `36%` RAM hard cap in source, and configure `PIN_MAX_MIB=5200` + `PIN_MARGIN_MIB=2048` + whole-layer pinning.
2. **Windows 11 DWM `~7,500 MiB` Silent VRAM-Paging Cliff**:
   - Pushing peak VRAM from `7,463 MiB` (`c3100`) to `7,577 MiB` (`c3220`) does not OOM, but crosses Windows 11 DWM's desktop compositor budget and triggers silent shared-VRAM paging, regressing median step time by **`+12.43 ms/step` (`-18.8%`)** ([under](benchmarks/results/ablation_dwm_cliff_c3100_under.json) vs [over](benchmarks/results/ablation_dwm_cliff_c3220_over.json)). Enforcing a uniform `64 MiB` cushion across all elastic tiers keeps peak VRAM at `7,429–7,495 MiB < 7,500 MiB`.

### Stage 5: Hardware Roofline Accounting (Why Optimization Stops Here)

Exact `0.1 ms` accounting of `12K` steady-state decode ([`optimized_roofline_profile.json`](benchmarks/results/optimized_roofline_profile.json), `n=540`, `ub=5` DFlash-2 verify, **`37.30 ms/step`** total):

| Component | Measured | Share | Physical Roofline Comparison |
|---|---:|---:|---|
| **GPU Skeleton + Cache (`wcopy / sel_sync`)** | `16.95 ms` | `45.4%` | `Split A` measured `12.88–14.5 ms` vs **`12.81 ms`** theoretical GDDR6 DRAM floor (**90–99.5% saturated**); `plan/smap/pin_up ~1 ms` |
| **CPU MoE Misses (`cpu_moe`)** | `9.25–9.65 ms` | `25.9%` | 8 GB VRAM + 16 GB RAM capacity & effective DDR5-5600 BW floor (`~18.5 ms` at 100K) |
| **DFlash-2 Draft (`draft`)** | `3.67 ms` | `9.8%` | `200.6 MiB` theoretical `256 GB/s` floor = `2.41 ms` + `1.26 ms` small-kernel / WDDM dispatch |
| **CUDA Graph Replay (`gpu_launch`)** | `2.01 ms` | `5.4%` | Decode CUDA Graphs **100.0% hit**; fixed Windows WDDM submit tax across 81 splits (`~25 μs/split`) |
| **Output Projection (`tgt_sync`)** | `1.89 ms` | `5.1%` | `output.weight` `418 MiB` theoretical floor = **`1.63 ms`** (`246 GB/s`, **96% GDDR6 peak**) |
| **Zero-Copy Sync (`ocopy`)** | `1.80 ms` | `4.8%` | Host↔GPU router/activation transfer floor |
| **N-gram + Verify + Post (`ple/spec_proc/post`)** | `1.10 ms` | `2.9%` | 38 GB NVMe N-gram only `0.22–0.44 ms`; `unpin_up` = **`0.00 ms`** |

Remaining theoretical GPU kernel headroom is **`< 0.5 ms/step` (`< 1.3%`)**; over `85–90%` of total step time is irreducible GDDR6/DDR5 bandwidth, capacity, and WDDM driver floor. Meaningful further gains require changing external hardware/OS constraints: Linux on the same laptop (eliminating both WDDM cliffs, est. `+12%–20%`), upgrading to 32 GB RAM (locking all `11.55 GiB` experts in RAM and enabling `--kv-offload-sparse`, est. `+20%–35%` at 100K–256K), or moving to a 12–16 GB VRAM GPU (`100–150+ t/s`).

---

## 4. End-to-End Real-World Benchmarks

### 4.1 Near-256K 6-Turn Real Codebase Audit + Local Verification (`~229K–260K`, up to `99.2%` of 256K)

> **Protocol** ([`benchmarks/run_near256k_replay.py`](benchmarks/run_near256k_replay.py)): Incrementally ingests real `llama.cpp` C++/CUDA source files across 4 turns, appends a 375-token warm tool delta on Turn 5, and asks the model on Turn 6 to emit a standalone Python script verifying 6 source invariants locally (`rc == 0`). All three engines passed **6/6 hard gates (`ALL_6_INVARIANTS_VERIFIED`, `0` errors, `0` `nvlddmkm 153`, `0 MiB` post-exit)**.
> *Transparency note*: Because the optimized source tree contains the added optimization code, the optimized run actually ingested **`260,018` tokens (`99.19%` of 256K — `+30.9K` more tokens than the two unmodified baselines' `~229K`)**, yet still finished far faster.

| Metric | Official Stock `llama.cpp b13075` bare | Official `Strata v0.2.29` (`256K kv-grow+MTP`) | **Optimized Build** | Speedup |
|---|---:|---:|---:|---|
| **Boot Time / Peak VRAM** | `13.02s` / `4,965 MiB` | `53.80s` / `6,991 MiB` *(+17 GB repack)* | **`10.61s` / `7,433 MiB`** (`99.2%` ctx `<7,500`) | `5.1×` faster boot vs Strata |
| **Peak Context (`%` of 256K)** | `228,446` (`87.15%`) | `228,945` (`87.34%`) | **`260,018` (`99.19%`, +30.9K load!)** | Near-full-window stress |
| **Total 6-Turn Wall Clock (excl. boot)** | `1,610.17s` (`26.84 min`) | `612.67s` (`10.21 min`) | **`417.52s` (`6.96 min`)** | **`3.86×` Stock / `1.47×` Strata** |
| **Weighted Decode TPS (all 6 turns)** | `12.28 t/s` | `23.93 t/s` | **`45.73 t/s`** | **`3.72×` Stock / `1.91×` Strata** |
| **T1 (`~39–48K`) Prefill / Decode** | `163.0` / `17.48 t/s` | `593.2` / `26.40 t/s` | **`1,163.6 t/s`** / **`36.33 t/s`** | `7.1×` pp / `2.1×` tg vs Stock |
| **T2 (`~99–108K`) Prefill / Decode** | `190.0` / `14.73 t/s` | `583.6` / `26.20 t/s` | **`953.9 t/s`** / **`43.43 t/s`** | `2.95×` Stock / `1.66×` Strata tg |
| **T4 (`~227–258K`) Prefill / Decode** | `179.0` / `10.92 t/s` | `495.3` / `21.70 t/s` | **`663.2 t/s`** / **`34.45 t/s`** | `3.15×` Stock / `1.59×` Strata tg |
| **T5 (`227–258.6K` warm 375t) TTFT / Decode** | `5.75s` / `11.25 t/s` | **`3.24s`** / `23.70 t/s` | `5.13s` *(258.6K)* / **`48.58 t/s`** | **`4.32×` Stock / `2.05×` Strata tg** |
| **T6 (`229–260K` codegen) TTFT / Decode** | `4.66s` / `11.01 t/s` | **`3.63s`** / `23.70 t/s` | `3.76s` *(260.0K)* / **`62.31 t/s`** | **`5.66×` Stock / `2.63×` Strata tg** |
| **Turn 6 Local Exec & Raw Artifacts** | **PASS** · [JSON](benchmarks/results/e2e_near256k_stock_b13075.json) / [py](benchmarks/results/e2e_near256k_stock_b13075_verify.py) | **PASS** · [JSON](benchmarks/results/e2e_near256k_strata_v0.2.29.json) / [py](benchmarks/results/e2e_near256k_strata_v0.2.29_verify.py) | **PASS** · [JSON](benchmarks/results/e2e_near256k_optimized.json) / [py](benchmarks/results/e2e_near256k_optimized_verify.py) | Auditable |

### 4.2 Agentic Coding & Visual Animation Task (`dsh --profile headless`)

> **Protocol** ([`benchmarks/run_e2e_pelican.py`](benchmarks/run_e2e_pelican.py)): Clears the workspace (`%USERPROFILE%\Desktop\default`), boots [`scripts/start-gsq-256k.bat`](scripts/start-gsq-256k.bat), and runs a real multi-turn `dsh --profile headless` (`xhigh`) coding task generating an animated SVG HTML page (`pelican-bicycle.html`).

- **Verified Outcome ([`e2e_pelican_optimized.json`](benchmarks/results/e2e_pelican_optimized.json), 7/7 gates PASS)**:
  - Completed cleanly with **`dsh` exit code `0`** in **`15.81 min` (`948.58s`)** (`10.19s` boot);
  - `9` real LLM turns generating **`51,849` output tokens** (`92.66%` KV cache hit, `66,930` peak context);
  - Weighted decode **`59.80 t/s`** (`T7` sustained **`61.59 t/s`** across `47,932` continuous tokens), warm small-delta TTFT **`0.45s` (`50t @ 15.8K`) / `0.67s` (`88t @ 15.1K`) / `0.81s` (`48t @ 63.8K`)**;
  - `50` decode checkpoints, peak VRAM **`7,429 MiB`**, `0 MiB` post-exit, `0` errors / `0` `nvlddmkm 153`, valid animated `pelican-bicycle.html` (`14,666 B`, `99` SVG elements + JS animation).

---

## 5. Quality & Correctness Verification

1. **Deterministic `temp=0` Parity**: Under aligned CPU precision (`cpu-share=1.0`, [`optimized_parity_101_cpu100.json`](benchmarks/results/optimized_parity_101_cpu100.json)), matches official Stock `llama.cpp b13075` Golden ([`golden_stock_b13075.json`](benchmarks/results/golden_stock_b13075.json)) at **`101/101` (`100.0%`) exact token parity** (`top5_kl_mean = 0.000820`). Production hybrid run passes CRT Math (`4427`), 100K/200K Needle-in-a-Haystack, 260K 6-invariant codegen, and native vision OCR (`top5_kl_mean = 0.000338`).
2. **Kernel-Level Bit-Exactness**: Every bit-exact custom kernel (45/45 Zen 4 `quants.c` variants, `SKIP_EMPTY_CPU_MOE`, `FA_FAST_COMPACT`, `TOP_K_MASK_SPLIT`, `dflash2_conv`, `MMQ-few` `EXACT-D1`, `MOE_SHORT_K_RPB=8`, elastic KV D2D growth) passed standalone `bit_diff = 0` verification.
3. **Lossless Speculative Decoding**: DFlash-2 `MXFP4` uses exact Leviathan rejection sampling (`--spec-draft-sampling probabilistic`), preserving the target model's output distribution mathematically.

---

## 6. Build & Reproduction Guide

### 6.1 Clone & Apply Unified Patch

```powershell
# 1. Clone llama.cpp and checkout base commit aa16847 (b13056)
git clone https://github.com/ggml-org/llama.cpp.git D:\llm\src\llama.cpp
git -C D:\llm\src\llama.cpp checkout aa16847d7c49c1094d076dc8e1cdd2413b485a98

# 2. From this repository root, apply the unified patch (63 files: 59 modified + 4 new Q4_0 MMA FA .cu)
git -C D:\llm\src\llama.cpp apply (Resolve-Path .\patches\qwen4-zen4-full.patch)
```

> Full file-by-file breakdown, CLI flags, and environment variable reference: [`patches/MANIFEST.md`](patches/MANIFEST.md).

### 6.2 Hybrid Windows Build (Zen 4 GCC 16.2 + MSVC CUDA 12.8 + CCCL 3.4.3)

```powershell
# Step A: Build CPU host & llama-server (CRITICAL: -DGGML_OPENMP=OFF; ON causes 2x regression!)
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
cmake -S D:\llm\src\llama.cpp -B D:\llm\build-zen4 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=C:/msys64/ucrt64/bin/gcc.exe `
  -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe `
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF `
  -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON `
  -DCMAKE_C_FLAGS="-O3 -march=znver4 -mtune=znver4" `
  -DCMAKE_CXX_FLAGS="-O3 -march=znver4 -mtune=znver4" `
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build D:\llm\build-zen4 --target llama-server ggml-cpu -j 8

# Step B: In a VS 2022 Developer Prompt, build sm_89 ggml-cuda.dll with CUDA 12.8 + header-only CCCL 3.4.3
cmake -S D:\llm\src\llama.cpp -B D:\llm\build-cuda -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CUDA=ON `
  -DGGML_CUDA_FA_ALL_QUANTS=OFF `
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" `
  -DCMAKE_CUDA_ARCHITECTURES="89" `
  -DCMAKE_CUDA_FLAGS="-I D:/llm/cccl-3.4.3/include" `
  -DCUDAToolkit_ROOT="D:/llm/cuda128"
cmake --build D:\llm\build-cuda --target ggml-cuda -j 8
```

Place `llama-server.exe`, `libllama*.dll`, `libmtmd.dll`, `ggml*.dll` (plus MSYS2 runtime DLLs) from `build-zen4` together with `ggml-cuda.dll` and CUDA 12.8 runtime DLLs from `build-cuda` in a single folder (e.g., `D:\llm\qwen4\bin-zen4\`), place the 4 GGUF files from Section 2.3 into `D:\llm\qwen4\models\GSQ-RCO\`, copy [`scripts/start-gsq-256k.bat`](scripts/start-gsq-256k.bat) into `D:\llm\qwen4\` (or run it with `set BASE_DIR=D:\llm\qwen4`), and launch it.

### 6.3 Reproducing Benchmarks

```powershell
# 1. Standardized 8-suite benchmark (quality / warm_ttft / prefill / rollback / decode / vision / wddm_ckpt / needle)
python benchmarks/run_bench.py --preset prod --suites all

# 2. Near-256K 6-turn real codebase audit & local verification
python benchmarks/run_near256k_replay.py --engine optimized

# 3. Official Strata v0.2.29 comparison / real dsh end-to-end replay
python benchmarks/run_strata_bench.py --help
python benchmarks/run_e2e_pelican.py --help
```

> Detailed controlled ablations and all falsified hypotheses / negative results are documented in [**`EXPERIMENTS.md`**](EXPERIMENTS.md).
