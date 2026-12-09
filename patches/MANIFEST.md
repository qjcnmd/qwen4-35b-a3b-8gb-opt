# Patch Manifest (`patches/MANIFEST.md`)

- **Upstream Base**: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) commit `aa16847d7c49c1094d076dc8e1cdd2413b485a98` (`b13056`, 2026-12-07)
- **Patch File**: [`qwen4-zen4-full.patch`](qwen4-zen4-full.patch) (`792,517 B`, verified `git apply --check` exit `0`)
- **Total Scope**: **`59` modified tracked files (`+11,551 / -852` lines) + `4` new CUDA template-instance `.cu` files (`+24` lines) = `63` files total**

---

## 1. VRAM Architecture & Pure-GPU Elastic KV Scaling

Reclaims **`634 MiB`** of static VRAM (`-514 MiB` FP16 FlashAttention shadow scratch, `-120 MiB` DFlash-2 `layer_inp_dev` SWA ring window) and dynamically trades unused 256K KV capacity (`1,800 MiB` at max context) into GPU MoE expert cache via pure-GPU D2D resizing (`0` extra host RAM, `0` PCIe KV traffic) under a uniform **`KV + MoE = 4,836 MiB`** invariant (`64 MiB` DWM headroom cushion at every tier).

- **`64K` default tier (`LLAMA_KV_GROW_INIT=65536`)**: KV `450 MiB` (`360 + 90`) → MoE cache **`4,379 MiB` (`+1,281 MiB` vs fixed 256K)**, `reserve_ub=512`, `idle=7,271 MiB`, zero mid-session resizes across `0–64K`.
- **`131K` tier (`64K -> 131K`)**: KV `900 MiB` → MoE cache **`3,926 MiB` (`+828 MiB`)**, `reserve_ub=256`.
- **`256K` tier (`131K -> 256K`)**: KV `1,800 MiB` → MoE cache **`3,036 MiB`**, `reserve_ub=128`; shrinks cleanly back to `64K` on context clear.

| File | Status | Role / Summary |
|---|---|---|
| `ggml/src/ggml-cuda/convert.cu` | Modified | Adds `dequantize_block_f16_rows` / `dequantize_block_q4_0_f16_rows_cuda` (`PR #34075`), fixing sparse QSA fallback to dense full-context dequant on `-ctk q4_0 -ctv q4_0`. |
| `ggml/src/ggml-cuda/fattn-common.cuh` | Modified | Adds native on-the-fly `Q4_0 -> half2` MMA tile loading (`PRMT + HSUB2 + HMUL2`) into swizzled SMEM + vectorized compaction helpers. |
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | Modified | Parameterizes `nstages` (`<= 34 KiB` SMEM) and element-stride pointer arithmetic for native `block_q4_0` MMA tiles. |
| `ggml/src/ggml-cuda/fattn.cu` | Modified | Dispatches `GGML_CUDA_FA_Q4_DIRECT=1`, suppresses the `512.00 MiB` FP16 K/V shadow scratch allocation, activates sparse QSA decode at `>= 8,192` tokens (`GGML_CUDA_FA_SPARSE_DECODE_MIN=4`), and adds 24-SM multi-block mask compaction. |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-q4_0-q4_0-dkq256-ncols2_{1,2,4,8}.cu` | **Added (4 files)** | Template instantiations for `DKQ=DV=256`, `Q4_0/Q4_0` MMA FlashAttention covering Qwen4 `n_head_kv=2, n_head=16` (`ncols2=8`). |
| `include/llama.h`, `src/llama-cparams.h`, `src/llama-model.cpp` | Modified | Exposes `llama_model_is_swa_all()`, ring-window `layer_inp_dev_rows` API, `kv_size_override`, and DFlash encoder flag (`PR #33537`). |
| `common/arg.cpp` | Modified | Adds `--kv-grow` / `--no-kv-grow` (default ON), opt-in `--kv-offload-sparse` (default OFF on 16 GB hosts), and `-cti` / `--cache-type-idx`. |
| `src/llama-kv-cells.h` | Modified | Adds `llama_kv_cells::resize_preserve(uint32_t new_n)` extending cell arrays in-place without calling `reset()`. |
| `src/llama-memory.h` | Modified | Adds `rewind()` for multi-pass layer-wise replay and `kv_size_override` for elastic KV initialization. |
| `src/llama-kv-cache.{h,cpp}` | Modified | Implements pure-GPU D2D prefix-copy `resize(new_kv)` (bit-exact when `!v_trans && n_stream == 1 && !offload_mapped`), multi-pass `(n_kv, n_kv_rows)` rewind, and skips unused `2.50 MiB` `idx_k_rot` buffer. |
| `src/llama-memory-hybrid-idx.{h,cpp}`, `src/llama-memory-hybrid.{h,cpp}`, `src/llama-memory-recurrent.{h,cpp}` | Modified | Coordinates lockstep attention + indexer KV growth/shrink, k-pool state replay, `LLAMA_KPOOL_RESERVE_NEW=256` (~`256 MiB` compute buffer saved at 256K), and GDN recurrent state snapshots across `rewind()`. |
| `ggml/src/ggml-alloc.c` | Modified | Adds optional `LLAMA_ALLOC_PEAK_LOG=1` peak-offset instrumentation (zero overhead when off). |

---

## 2. Zero-VRAM Async Layer-Wise Prefill (`LW-2`) & Warm-Turn Fast Path

Borrows the `[PIN]` tail of `--moe-cache-mib` (`0.0 MiB` extra VRAM) for `2 × 330 MiB` weight double-buffers + dynamic residual, overlaps NVMe Direct I/O (`DIRECT_IO=2`) and PCIe H2D 100% behind GPU compute via a dedicated background thread, and routes warm follow-up turns (`<= 768` tok at `<= 64K`, `<= 384` tok at `>= 128K`) through chained sparse micro-ubatches (`LLAMA_SPARSE_UBATCH=31`) with zero cache wipe.

| File | Status | Role / Summary |
|---|---|---|
| `src/llama-context.{h,cpp}` | Modified | Implements `llama_lw_uploader` background thread, `lw_scope_guard`, `LLAMA_LAYERWISE_DYN_BORROW=1`, `moe_cache->is_warm()` adaptive warm-turn threshold, `BF16` SWA-ring `layer_inp_dev` (`40 MiB` vs `160 MiB`), 6-step zero-spike `resize_kv_and_moe_cache()`, 4-slot `gf_res_prev` arena separation for `ctx_dft`, and adaptive `LLAMA_RESERVE_UBATCH_FULL_CTX=128`. |
| `src/llama-graph.{h,cpp}` | Modified | Adds `lw_il0`/`lw_il1`/`lw_resid`/`lw_weights`, `build_lw_inp/out/inputs()`, `lw_weight()` in `build_lora_mm_id()`, partial-layer `build_layer_inp_dev()`, and `need_attn`/`need_kq_mask` gates to skip dead GDN/QSA masks. |
| `src/models/qwen4exp.cpp` | Modified | Hooks `lw_begin()`..`lw_end()`, `has_ple_in_pass` (runs 38 GiB NVMe N-gram 1× instead of 40×), `has_qsa_in_pass`, `LLAMA_OVERLAP_SHEXP` DAG ordering, and `attn_mix.cur` DFlash-2 tap. |

---

## 3. Asymmetric MoE Cache, Bounded Async `[UNP]` Promotion & Windows WDDM Stability

Eliminates both Windows 11 WDDM cliffs (`~6,336 MiB` deferred page-locking `nvlddmkm 153` crash and `~7,500 MiB` DWM silent VRAM-paging cliff) and drops synchronous `[UNP]` decode stalls from `15.8 ms/step` (with `292 ms` cold bursts) to **`0.00 ms/step`**.

| File | Status | Role / Summary |
|---|---|---|
| `src/llama-moe-cache.{h,cpp}` | Modified | Implements `_WIN32` `36%` physical RAM pinning hard cap + `PIN_WHOLE_LAYER=1` + `PIN_FREE_MARGIN_MIB=2048`; `skip_neg1` (`n_zero=0`, `-118 MiB` VRAM); `[UNP]`-first / `[PIN]`-tail borrowable layout + `release_device_buffers()` / `realloc_device_buffers()` for elastic KV scaling; `DIRECT_IO=2` (prefill-only Direct I/O) + `was_cold`-only `COLD_UNP_DIO=1`; CRF-ranked `PREFILL_WARM=1`; Pin-First asymmetric cache (`ADMIT_RATIO=1.2`, `UNPIN_BOOST=2.0`, `UNPIN_ADMIT=2.0`, `UNPIN_CPU_SHARE=0.05`); `PREFILL_CPU_SHARE=1.0`; and bounded background async `[UNP]` promoter (`ASYNC_PROMOTE=1`, `MAX_QUEUE=16`, `MAX_GROUP=4`). |
| `ggml/src/ggml-cuda/batch-copy.cu` | Modified | **Windows WDDM crash fix**: disables `cudaHostRegister`-based `ggml_cuda_copy_tensor_n` on `_WIN32` by default (opt-in via `GGML_CUDA_WDDM_BATCH_COPY=1`), eliminating deferred page-lock `CUDA_ERROR_OUT_OF_MEMORY + nvlddmkm 153` on 71.5 MiB checkpoint saves while speeding checkpoints from `38–92 ms` to `25–31 ms`. |
| `tools/server/server-context.cpp` | Modified | Implements decode-time Gated DeltaNet recurrent checkpoints (`LLAMA_DECODE_CKPT=1` on `</think>`, `<tool_call>`, 2048-tok stride, and turn end), upstream `PR #34101` checkpoint thinning, `PR #33379` sampler-clone skip, and optional `LLAMA_STEP_PROFILE=1`. |

---

## 4. Ada Lovelace (`sm_89`) CUDA Kernel Optimizations & WDDM Parallelism

All custom GPU optimizations live strictly in `ggml/src/ggml-cuda/`, are independently env-var toggleable, and passed standalone L2-busted RTX 4060 parity tests plus end-to-end `101/101` exact `temp=0` parity against Stock `llama.cpp b13075`.

| File(s) | Env Toggle (Default) | Mechanism & Verified RTX 4060 Impact |
|---|---|---|
| `ggml-cuda.cu` | `GGML_CUDA_WDDM_FLUSH=1`, `GGML_CUDA_GRAPH_FAST_CHECK=1` | Rings Windows WDDM GPU doorbell via `cudaStreamQuery()` (+7.35% via true GPU/CPU overlap); zero-copy in-place CUDA Graph node compare + single map lookup; fixes missing `ggml_cuda_set_device()` on teardown. |
| `fusion.cu`, `lightning-indexer.{cu,cuh}` | `GGML_CUDA_INDEXER_FUSE_GATHER=1`, `GGML_CUDA_INDEXER_H4_MMA=1`, `GGML_CUDA_INDEXER_SMALL_TILE=1` | Fuses `GET_ROWS(kpool Q4_0) -> RESHAPE -> LIGHTNING_INDEXER` (eliminates `293 MB` `F32` materialization/step); adds `sm_89` FP16 Tensor Core `m16n8k16` kernel for `N_HEAD=4, N_EMBD=128` (**`3.86×`** 229K decode, **`2.74×`** 229K prefill); shares K tiles across `n_batch=2..7`. |
| `fattn.cu`, `fattn-common.cuh` | `GGML_CUDA_FA_FAST_COMPACT=1` | Vectorized `uint4` IEEE-754 finite test + 2-pass 32-chunk multi-block sparse FA compaction across all 24 SMs (**`3.39×`** 224K decode, `bit_diff=0`). |
| `top-k.cu`, `top-k-mask.cu` | `GGML_CUDA_TOP_K_FUSED_RADIX=1`, `GGML_CUDA_TOP_K_CUB_MAX_ROWS=1`, `GGML_CUDA_TOP_K_MASK_SPLIT=1` | 1-block-per-row L2-resident 3-pass `11+11+10`-bit fused radix Top-K with exact tie-breaking (**`4.10×`** 229K prefill, **`2.17×`** decode) + CCCL 3.4.3 `DeviceTopK` for `nrows=1` + multi-block `int4` `TOP_K_MASK` (`bit_diff=0`). |
| `fusion.cu`, `gated_delta_net.{cu,cuh}`, `ssm-conv.{cu,cuh}` | `GGML_CUDA_FUSE_DFLASH2_CONV=1` | Fuses 30/30 GDN `ssm_conv` + prologue chains (`PR #33868`), applies `PR #34089` `may_alias` relaxation, and fuses all 9 ops of `build_dflash2_conv` `k=2` into 1 kernel (`180 -> 20` launches/step, **`7.35×`**, `bit_diff=0`). |
| `mmq-few.cu`, `mmvq.cu`, `mmvf.cu` | `GGML_CUDA_MMQ_FEW_SHORT_K=1`, `IQ4_XS_MIN=5`, `MXFP4=1`, `IQ3_S_DOWN=1`, `MOE_SHORT_K_RPB=8`, `SMALL_N_OPT=0` (`mmq-few`) | 24-SM Ada `sm_89` Tensor Core `MMQ-few` tuning for dense `Q8_0` (`hc_up` **`1.68×`**), `IQ4_XS` at `ub=5`, native `MXFP4` DFlash-2, and non-fused `IQ3_S` `ffn_down_exps` (**`2.05×`**, `EXACT-D1 bit_diff=0`), plus `rows_per_block=8` in `mul_mat_vec_q_moe` (`1.21–1.31×`, `bit_diff=0`). |
| `common/common.{h,cpp}`, `ggml-cuda/{common.cuh,fattn.cuh,fattn-vec.cuh}` | `GGML_CUDA_MAPPED_NOSYNC_Q4=1` | Opt-in `--kv-offload-sparse` (`PR #33774`, default OFF on 16 GB hosts; zero-sync raw `Q4_0` sparse gather for `>= 32 GB` RAM hosts). |

---

## 5. Zen 4 AVX-512 Fused CPU MoE, Scheduler & Lossless Speculative Decoding

| File | Status | Role / Summary |
|---|---|---|
| `ggml/src/ggml-cpu/ggml-cpu.c` | Modified | Implements `ggml_compute_forward_moe_ffn_fused` (`LLAMA_CPU_MOE_FUSE=1`, fused `up + gate + swiglu + down`, 7→3 barriers, 1.49× faster) + `LLAMA_MOE_REDUCE_SPLIT=1` (fused CPU weighted MoE reduction, 8× smaller H2D `320 -> 40 KiB/layer`) + L1-fused SwiGLU+`quant_dn`. |
| `ggml/src/ggml-cpu/arch/x86/quants.c`, `quants.h` | Modified | Zen 4 AVX-512 `quantize_row_q8_K` (2.03×), `zmm_g256` `IQ3_S`, multi-column `_nc` kernels for all GSQ-RCO formats, and `LLAMA_CPU_R3_QUANTS=1` (`VPOPCNTB` + `VPERMW` + 256-bit VNNI: `IQ2_XXS` `1.48×`, `IQ2_XS` `1.38×`, `Q4_K` `1.11×`, `IQ2_S` `1.07×`, `IQ3_XXS` `1.07×`; 45/45 bit-exact `0.0`). |
| `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp` | Modified | Zero-copy `CUDA_Host` fast path (`LLAMA_SCHED_PINNED_STAGE=1`), `LLAMA_SCHED_DEFER_HOST_SYNC=1`, bit-exact `LLAMA_SCHED_SKIP_EMPTY_CPU_MOE=1`, windowed `LLAMA_SCHED_PROFILE`, opt-in `LLAMA_SCHED_SKIP_PREFETCH` (default `0`), and `prefetch_events` UAF fix on teardown. |
| `src/models/{dflash,dflash2,dspark,lilicorr}.cpp`, `models.h`, `common/{sampling,speculative}.{h,cpp}` | Modified | `PR #33537` (`inp_out_ids` Anchor-0 preservation), `PR #33379` RNG state preservation across speculative rollback, and opt-in lossless `LLAMA_DFLASH2_TOP_P` / `ADAPT_N_MAX` controls (default OFF). |

---

## 6. CLI Flag & Environment Variable Reference

### 6.1 Custom CLI Flags

| Flag | Env Var Alias | Default | Purpose |
|---|---|---:|---|
| `--kv-grow` / `--no-kv-grow` | `LLAMA_ARG_KV_GROW` / `LLAMA_KV_GROW` | `enabled` (`1`) | Pure-GPU in-place elastic KV scaling (`64K -> 131K -> 256K -> 64K`) coupled with dynamic MoE cache (`KV + MoE = 4,836 MiB`). |
| `--kv-offload-sparse` / `--no-kv-offload-sparse` | `LLAMA_ARG_KV_OFFLOAD_SPARSE` | `disabled` (`0`) | Opt-in for `>= 32 GB` RAM hosts: stores sparse-attention main KV in zero-copy `CUDA0_Mapped`. |
| `-cti` / `--cache-type-idx <TYPE>` | `LLAMA_ARG_CACHE_TYPE_IDX` | same as `-ctk` | Sets quantization type specifically for QSA indexer keys (`q4_0` default when `-ctk q4_0`). |

### 6.2 Key Environment Variables (`scripts/start-gsq-256k.bat` vs Code Defaults)

| Variable | Launcher | Default | Purpose |
|---|---:|---:|---|
| `LLAMA_KV_GROW` / `INIT` / `SHRINK` / `CUSHION_MIB` | `1` / *(def)* | `1` / `65536` / `1` / `64` | Pure-GPU elastic KV + MoE VRAM scaling with uniform `64 MiB` Win11 DWM cushion at all tiers. |
| `GGML_CUDA_WDDM_FLUSH` | `1` | `1` | Rings Windows WDDM GPU doorbell via `cudaStreamQuery()` for GPU/CPU overlap. |
| `GGML_CUDA_FA_Q4_DIRECT` / `FA_FAST_COMPACT` | *(def)* | `1` / `1` | Native `Q4_0 -> half2` MMA FA (`-514 MiB` VRAM) + 24-SM multi-block sparse compaction (`3.39×`). |
| `GGML_CUDA_INDEXER_FUSE_GATHER` / `H4_MMA` / `SMALL_TILE` | *(def)* / *(def)* / `1` | `1` / `1` / `1` | Direct `Q4_0` pooled-key gather fusion + `sm_89` `N_HEAD=4` FP16 MMA (`3.86×` dec / `2.74×` pp). |
| `GGML_CUDA_TOP_K_FUSED_RADIX` / `CUB_MAX_ROWS` / `MASK_SPLIT` | *(def)* / `1` / *(def)* | `1` / `1` / `1` | L2-resident 3-pass radix Top-K (`4.10×` pp / `2.17×` dec) + CCCL 3.4.3 `nrows=1` + multi-block mask. |
| `GGML_CUDA_FUSE_DFLASH2_CONV` / `MMQ_FEW_*` / `MOE_SHORT_K_RPB` | *(def)* | `1` / `8` | 9-op DFlash-2 conv fusion (`7.35×`) + 24-SM Ada `MMQ-few` (`Q8_0`/`IQ4_XS`/`MXFP4`/`IQ3_S`) + `rpb=8`. |
| `GGML_CUDA_WDDM_BATCH_COPY` | *(def)* | `0` | Keeps `batch-copy.cu` disabled on `_WIN32` to prevent deferred `cudaHostRegister` OOM (`nvlddmkm 153`). |
| `LLAMA_CPU_MOE_FUSE` / `LLAMA_CPU_R3_QUANTS` / `LLAMA_MOE_REDUCE_SPLIT` | *(def)* / *(def)* / `1` | `1` / `1` / `1` | Zen 4 AVX-512 4-op fused CPU MoE + bit-exact `VPOPCNTB`/`VPERMW` quants + fused weighted reduction. |
| `LLAMA_SCHED_SKIP_EMPTY_CPU_MOE` / `DEFER_HOST_SYNC` / `SKIP_PREFETCH` | `1` / `1` / *(def)* | `1` / `1` / `0` | Skips empty CPU MoE splits, defers host syncs; keeps `SKIP_PREFETCH=0` to overlap D2H with Split A. |
| `LLAMA_LAYERWISE_PREFILL` / `SLOTS` / `BORROW_CACHE` / `ASYNC_UPLOAD` / `DYN_BORROW` | `1`/`2`/`1`/`1`/*(def)* | `0`/`2`/`1`/`1`/`1` | Zero-VRAM tail-borrowed double-buffered async layer-wise prefill (`1,185–1,309 t/s`). |
| `LLAMA_LAYERWISE_MIN_TOKENS` / `LLAMA_SPARSE_UBATCH` / `PREFILL_CPU_SHARE` | `768` / `31` / `1.0` | `768`(`<=64K`)/`384` / `31` / `1.0` | Warm-turn sparse micro-ubatch fast path (`moe_cache->is_warm()` gated, `0` cache wipe). |
| `LLAMA_LAYER_INP_RING` | `1` | `1` | Caps DFlash-2 `layer_inp_dev` to `2,048` rows (`40 MiB` vs `160 MiB`, `-120 MiB` VRAM). |
| `LLAMA_MOE_CACHE_DIRECT_IO` / `ASYNC_PROMOTE` / `ASYNC_MAX_QUEUE` / `MAX_GROUP` | `2` / *(def)* | auto / `1` / `16` / `4` | Prefill-only Direct I/O + bounded zero-stall background `[UNP]` decode promotion (`unpin_up -> 0.00 ms`). |
| `LLAMA_MOE_CACHE_PIN_MAX_MIB` / `PIN_MARGIN_MIB` / `PIN_WHOLE_LAYER` | `5200` / `2048` / *(def)* | `36%` / `2048` / `1` | Safe host-pinned ceiling on 16 GB Windows WDDM with `>= 2 GiB` Standby RAM headroom. |
| `LLAMA_DECODE_CKPT` / `LLAMA_KPOOL_RESERVE_NEW` / `LLAMA_DFLASH2_TOP_P` | `1` / `256` / `0.0` | `0` / `256` / `0.0` | Decode-time GDN checkpoints, bounded k-pool reserve, lossless untruncated DFlash-2 draft. |
