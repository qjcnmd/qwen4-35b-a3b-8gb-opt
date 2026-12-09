# Qwen4-35B-A3B (256K) on 8 GB VRAM + 16 GB RAM (Windows 11)

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

> 在一台消费级 **Windows 11 笔记本（RTX 4060 Laptop 8 GB VRAM + Ryzen 7 7840H 8C/16T + 16 GB DDR5-5600 + 1 TB NVMe）** 上，面向 **Qwen4-35B-A3B**（`GSQ-RCO IQ3_XXS`，保留原版 BF16 **99.6%** 能力；完整 **256K 上下文 `-c 262144`**、**原生多模态视觉 BF16 CPU `mmproj` 0 显存**、**`xhigh` 深度思考**、**严格无损 DFlash-2 MXFP4 推测解码**）进行的系统级推理优化与硬件极限实测。

---

## 1. 核心结果一览（Baselines vs Optimized Build）

> **评测口径**：以下所有结果均在同一台笔记本（插电 AC 满载、空闲 CPU）、同一份 `GSQ-RCO IQ3_XXS` GGUF 权重、同一套确定性评测脚本 [`benchmarks/run_bench.py`](benchmarks/run_bench.py) 与 [`benchmarks/run_near256k_replay.py`](benchmarks/run_near256k_replay.py) 下实测产出；每个指标均链接至 `benchmarks/results/` 中的原始未修改 JSON。所有测试硬门槛：**峰值显存 `<= 7,650 MiB`**、**`temp=0` 逐 token 无损对标**、**`0` CUDA / `nvlddmkm 153` 报错**、**退出后显存归零（`0 MiB`）**。

### 1.1 标准化基准对比（`-c 262144`, `xhigh`, 2026-12-08/09 最新官方原版 vs 优化版）

| 测试项 | Official Stock `llama.cpp b13075` 裸跑 *(最优原版)* | Official Stock `llama.cpp b13075` + DFlash-2 (`c2000`) | Official `Strata v0.2.29 / 0.1.77` (`256K kv-grow+MTP`) | **Optimized Build** (`patches/qwen4-zen4-full.patch`) | 原始数据 JSON |
|---|---|---|---|---|---|
| **冷启就绪 / 峰值显存** | `13.9s` / `5,027 MiB` *(+DFl2 c0: `5,341`)* | `12.4s` / `7,369 MiB` *(+MTP: `7,755` 超限)* | `48.8s` / `6,539 MiB` *(需 +17 GB 磁盘重打包)* | **`10.6–11.7s` / `7,495 MiB`** *(空载 `7,271`, 实战 `7,429–7,433` `<7,500` DWM 悬崖)* | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [dfl2](benchmarks/results/baseline_stock_b13075_dflash2_c2000.json) / [mtp](benchmarks/results/baseline_stock_b13075_mtp.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **CRT 数学推理 (`temp=0`)** | PASS `16.48 t/s` (`25.84s` TTFT) | PASS `18.62 t/s` (`6.69s`) | PASS `36.50 t/s` (`4.34s`) | **PASS `89.35 t/s` (`4.81s`, 5.4× Stock / 2.4× Strata)** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **10K 冷启动 Prefill / Decode** | `44.92s` (`248.1 t/s`) / `16.76 t/s` | `74.27s` (`149.6 t/s`) / `10.94 t/s` | `15.98s` (`693.0 t/s`) / `22.10 t/s` | **`9.41s` (`1,184.7 t/s`, 4.8× Stock) / `57.33 t/s`** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **30K 冷启动 Prefill / Decode** | `103.97s` (`290.3 t/s`) / `15.68 t/s` | `199.15s` (`151.3 t/s`) / `10.29 t/s` | `29.19s` (`1,114.6 t/s`) / `26.00 t/s` | **`23.05s` (`1,309.4 t/s`, 4.5× Stock) / `40.76 t/s`** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **8K 热轮 TTFT (`21 / 33 / 134 / 524 / 2055` tok)** | `0.90 / 1.25 / 2.22 / 6.38 / 9.14s` | `1.32 / 1.63 / 3.19 / 3.82 / 13.61s` | `0.74 / 0.98 / 1.37 / 2.03 / 3.08s` | **`0.43 / 0.47 / 1.46 / 2.67 / 3.50s`** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **工具调用参数重排回滚 TTFT / 解码** | `1.52s` / `17.72 t/s` (`99.6%`) | `2.64s` / `13.17 t/s` (`99.6%`) | `3.38s` / `25.30 t/s` (`92.1%`) | **`0.51s` (6.6× Strata) / `72.11 t/s` (4.1× Stock / 2.9× Strata)** *(T1 `71.59 t/s`)* | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **12K 编程 Decode（`xhigh temp=1.0` / `temp=0`）** | `16.81 t/s` (`229.5` pp) / `17.95 t/s` | `12.81 t/s` (`145.4` pp) / `11.77 t/s` | `28.50 t/s` (`688.6` pp) / `32.80 t/s` | **`55.99 t/s` (`1,250.4` pp, `42.2 ms/st`) / `55.40 t/s` (`0.60s` TTFT)** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **5 轮连贯 Agent (`10K -> 50K`)** | *(单轮 30K 已需 104s)* | *(单轮 30K 已需 199s)* | — | **`10.02s` 均 TTFT / `60.48 t/s` 加权** *(均 `63.37`, **T2 `80.21`**, **T5 `78.60 t/s`**)* | [opt](benchmarks/results/optimized_full_suite.json) |
| **100K 上下文大海捞针 Prefill / Decode** | *(预估 >400s pp)* | *(预估 >650s pp)* | PASS `93.4s` (`1,159.6`) / `21.30 t/s` | **PASS `87.0s` (`1,154.9 t/s`) / `39.00 t/s` (1.83× Strata)** | [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **200K 上下文大海捞针 Prefill / Decode** | — | — | — | **PASS `211.3s` (`952.2 t/s`) / `45.26 t/s`** | [opt](benchmarks/results/optimized_full_suite.json) |
| **多模态视觉 `/v1/messages` SSE（0 显存）** | PASS `12.76s` / `18.71s` (`0 MiB` Δ) | PASS `7.79s` / `18.84s` (`0 MiB` Δ) | PASS `7.48s` / `15.16s` (`0 MiB` Δ) | **PASS `5.53s` / `6.98s` (2.7× Stock / 2.2× Strata, `0 MiB` Δ)** | [bare](benchmarks/results/baseline_stock_b13075_bare.json) / [strata](benchmarks/results/baseline_strata_v0.2.29_256k.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **质量对标（`temp=0` vs Stock Golden）** | **Golden (`101/101`)** | `101/101`, `KL=6.6e-4` | CRT PASS | **`101/101` (`100%`, `KL=8.2e-4`)**; 生产混跑 `KL=3.4e-4` | [golden](benchmarks/results/golden_stock_b13075.json) / [parity](benchmarks/results/optimized_parity_101_cpu100.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **WDDM `nvlddmkm 153` / 退出显存** | `0` / `0 MiB` | `0` / `0 MiB` | `0` / `0 MiB` | **`0` / `0 MiB`** *(10 轮检查点压测全过)* | [opt](benchmarks/results/optimized_full_suite.json) |

> **客观权衡：未改版外部引擎在哪些方面仍有优势？**
> - **官方 `Strata v0.2.29 / 0.1.77`**：凭 `--kv-grow` 将 256K 峰值显存压在 `6,539–6,991 MiB`（显存余量更大），在中等增量热轮（`524–2,055` tok：`2.03–3.08s` vs `2.67–3.50s`）及 227K 超长上下文的 `375` tok 热轮上 TTFT 略优，且无需源码编译。其代价是需额外 `~17 GB` 磁盘重打包、冷启动 `~49–54s`（vs `11s`），且在 16 GB Windows 上其 8 GiB 系统预留底线导致常驻内存专家归零（`0.00 GiB`，每轮从 SSD 流式读 `114.8 MB`），解码和预填充明显落后。
> - **官方 Stock `llama.cpp b13075` bare**：峰值显存仅 `4,965–5,027 MiB`、零配置即可稳定跑通近 256K，但 6 轮代码库审计总耗时 `26.84 min`（vs 本方案 `6.96 min`）。另外实测证实：在未打补丁的原版 `b13075` 上直接开启 `+DFlash-2`（[c2000](benchmarks/results/baseline_stock_b13075_dflash2_c2000.json) / [c0](benchmarks/results/baseline_stock_b13075_dflash2_c0.json)）或 `+MTP`（[mtp](benchmarks/results/baseline_stock_b13075_mtp.json)），反而因缺少 `PR #33695` 与显存/IO 协同优化而**比裸跑更慢**（`9.86–12.81` vs `16.81 t/s`）。

---

## 2. 测试环境与复现清单（Hardware & Software Manifest）

### 2.1 硬件平台与实测物理约束

| 组件 | 规格 | 实测物理上限 / 关键约束 |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace, `sm_89`, 24 SMs) | **8 GB GDDR6（`7,956 MiB` 可用，`256 GB/s` 理论带宽）**；Windows 11 DWM 无换页甜点上限 **`~7,500 MiB`**，安全硬门禁 **`<= 7,650 MiB`** |
| **PCIe 总线** | PCIe Gen4 x8 | 锁页 DMA 实测峰值 `~13.4 GB/s`；未锁页同步拷贝仅 `~2–3 GB/s` |
| **CPU** | AMD Ryzen 7 7840H (Zen 4, 8C / 16T, AVX-512 + VNNI + BF16) | 物理核绑定 `-t 8 -C 0x5555` 实测优于 SMT `-t 12/16`；量化算子受 DDR5 实际带宽（`~20–25 GB/s`）制约 |
| **内存** | 16 GB DDR5-5600 (`2 × 8 GB Samsung M425R1GB4BB0-CWMOD`) | 可见内存 `15,554 MiB`；**Windows WDDM 物理锁页崩溃红线约 `40–41%`（`~6,336 MiB`）**，安全硬上限 `5,200 MiB`（`36%`）且须留 `>= 2,048 MiB` Standby 内存给视觉与检查点 |
| **存储** | 1 TB NVMe SSD (`UMIS RPEYJ1T24MKN2QWY`) | Direct I/O 8 线程实测 `~1.9–2.36 GB/s`（承载 38.15 GiB N-gram 表及未锁页专家） |
| **OS & 驱动** | Windows 11 Home 26300 / NVIDIA Driver `610.74` (WDDM) | 全量评测硬要求 `nvlddmkm Event ID 153 == 0` |

### 2.2 工具链与对照版本

| 组件 | 版本 / Commit | 关键编译与运行说明 |
|---|---|---|
| **源码基线** | `ggml-org/llama.cpp` `b13056` (`aa16847d7c49c1094d076dc8e1cdd2413b485a98`, 2026-12-07) | 全部修改打包在 [`patches/qwen4-zen4-full.patch`](patches/qwen4-zen4-full.patch)（63 文件） |
| **Stock `llama.cpp` 对照** | `ggml-org/llama.cpp` `b13075` (`c0bdc415`, 2026-12-08, Win CUDA 12.4) | 官方未修改预编译包 |
| **Stock `Strata` 对照** | `Niko1221/Strata` `v0.2.29` / `strata-q4-lite-0.1.77` (2026-12-08) | 官方未修改预编译包 |
| **Host 编译器** | MSYS2 UCRT64 GCC `16.2.0` + CMake `4.4.3` + Ninja | 必须 **`-DGGML_OPENMP=OFF`**（`ON` 会导致 2× 退化）、`-O3 -march=znver4 -mtune=znver4` |
| **CUDA 工具链** | MSVC BuildTools + NVIDIA CUDA `12.8.93` + **CCCL `3.4.3`** (header-only) | `-DCMAKE_CUDA_ARCHITECTURES=89` + 原生 `Q4_0` MMA FA + `cub::DeviceTopK` |

### 2.3 模型与 SHA-256 校验

> 目标模型 **Qwen4-35B-A3B**：40 层混合架构（30 层 Gated DeltaNet 循环层 + 10 层 QSA 稀疏 GQA 注意力层，`DKQ=DV=256`，`n_head=16 / n_head_kv=2`，Indexer `N_HEAD=4, top_k=2048`），每层 256 专家、Top-8 激活 + 共享专家，外加 20.5B BF16 Per-Layer N-gram 表（`38.15 GiB`，驻留 NVMe）。

| 角色 | 文件名 | 大小 | SHA-256 |
|---|---|---|---|
| **主模型（分片 1/2，MoE+稠密）** | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | `14.47 GiB` | `187F5736FDBB6E5A9446AC3B84F3F161A5C031FB29EBD0D413D62B7ED3D5457D` |
| **主模型（分片 2/2，BF16 N-gram）** | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` | `38.15 GiB` | `7ACAC59CC1BC60D702B85CB99BEE81F9912A011B91E6051F836AF5D45F70AD49` |
| **无损推测解码草稿** | `dflash2-Qwen4-35B-A3B-MXFP4.gguf` | `211.0 MiB` | `98F618F2A6A0483F091BF52C821AF20CECCA4F6077B85152C9FC5141F96DFF68` |
| **多模态视觉编码器（CPU）** | `mmproj-Qwen4-35B-A3B-BF16.gguf` | `861.0 MiB` | `93D26DB1C905EA7FE0635CD85FF7622C477B94DC5D6FBE3F9926A14AD123D69A` |

---

## 3. 从基线到硬件极限的五步优化路线

在 8 GB 显存 + 16 GB 内存 + Windows 11 WDDM 上运行 `14.47 GiB` 主干 + `38.15 GiB` N-gram + `256K` 上下文 + 视觉，需要依次打穿 **显存墙、预填充/热轮 I/O 墙、CPU/GPU 算子与并行墙、Windows WDDM 驱动双悬崖**，最后以硬件 Roofline 核账验证物理底板。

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

### 第一步：打破 8 GB 显存墙（静态回收 `634 MiB` + 纯 GPU 原地弹性 `--kv-grow`）

1. **原生 `Q4_0 -> half2` MMA FlashAttention（回收 `514.03 MiB`）**：原版 `fattn.cu` 为 256K `Q4_0` KV 预分配了 `512 MiB` 的 FP16 影子反量化缓冲（`CUDA0 compute buffer = 680.02 MiB`）。通过 `GGML_CUDA_FA_Q4_DIRECT=1` 在 Tensor Core MMA tile 加载时原位反量化 `block_q4_0 -> half2`（配 4 个 `DKQ=256` 模板实例与 `PR #34075` 稀疏行反量化），将主计算缓冲压至 **`165.99 MiB`** 且把 FA KV 显存带宽降低 **3.56×**。
2. **SWA 环形 `layer_inp_dev`（回收 `120 MiB`）**：DFlash-2 草稿模型仅使用 `2,048` 滑动窗口，`LLAMA_LAYER_INP_RING=1` 将 5 层目标特征缓冲从 `8,192` 行（`160 MiB`）裁至 `2,048` 行（`40 MiB`）。
3. **纯 GPU 原地弹性 `--kv-grow` ↔ 动态 `llama_moe_cache` 联动（日常 `0–64K` 再多赚 `+1,281 MiB` MoE 显存！）**：
   - 256K QSA 主 KV（`1,440 MiB`）+ Indexer KV（`360 MiB`）共占 **`1,800 MiB`**，但在日常 `4K–64K` 对话中超过 75% 全程装着全零空字节。
   - 本方案保持 `cparams.n_ctx = 262144` 不变（RoPE/YaRN/API 完全透明），按 **`64K -> 131K -> 256K -> 64K`** 纯 GPU D2D 原地弹性伸缩 KV，同步动态缩放 `llama_moe_cache`——**不占 1 字节额外系统内存、0 PCIe KV 流量**，且过渡前先释放 MoE 显存确保全程零显存尖峰，所有档位严守 **`KV + MoE = 4,836 MiB`**（含统一 `64 MiB` Win11 DWM 余量）：

| 弹性档位 (`LLAMA_KV_GROW=1`) | KV + Indexer (`Q4_0`) | GPU MoE 专家缓存 | 预留微批 `reserve_ub` | 空载 / 峰值显存 |
|---|---:|---:|---:|---:|
| **`64K` 默认档 (`0–64K` 零重分配)** | `450 MiB` (`360+90`) | **`4,379 MiB`** *(+1,281 MiB)* | `512` | `7,271` / `7,407–7,469 MiB` |
| **`131K` 档 (`64K -> 131K`)** | `900 MiB` (`720+180`) | **`3,926 MiB`** *(+828 MiB)* | `256` | `7,253` / `<= 7,469 MiB` |
| **`256K` 满窗档 (`131K -> 256K`)** | `1,800 MiB` (`1,440+360`) | **`3,036 MiB`** | `128` | `7,271` / `7,433–7,495 MiB` |

*(注：同样实现了面向 `>= 32 GB` 内存机器的 `--kv-offload-sparse`，但 16 GB Windows 实测因挤占 WDDM 锁页额度导致预填充暴跌 `-36% ~ -46%`，默认关闭，详见 [`EXPERIMENTS_ZH.md`](EXPERIMENTS_ZH.md)。)*

### 第二步：消除预填充扫盘墙与热轮 TTFT 断崖

1. **零额外显存异步双缓冲 Layer-Wise Prefill（`LW-2` + `DIRECT_IO=2`）**：标准 ubatch 预填充每处理 128–512 token 就要把全模型 `~9–11.5 GiB` 专家从内存/SSD 重扫一遍（仅 `149–290 t/s`）。`LW-2` 借用 `--moe-cache-mib` 尾部 `[PIN]` 分区作为 `2 × 330 MiB` 权重双缓冲和动态残差（`0 MiB` 额外显存），由后台 `llama_lw_uploader` 线程配合 8 线程预填充专用 Direct I/O（`DIRECT_IO=2`，解码仍保留 OS Standby 缓存）把磁盘和 PCIe 传输 **100% 藏在 RTX 4060 计算背后**，每 8,192 token 仅扫盘 1 次，将 10K/30K 预填充拉升至 **`1,185–1,309 t/s`（4.5–4.8× 原版）**。
2. **`moe_cache->is_warm()` 门控的热轮快路径**：原版 `min_tokens=32` 导致多轮 Agent 对话每有 33–512 token 新工具输出就会误触整模型 `LW-2` 扫盘并清空 MoE 缓存（TTFT 卡死 `~3.2s`）。改为仅在冷缓存时用 `32` token 触发 `LW-2`，热缓存下默认 `<= 768` tok（`<= 64K` 档）/`<= 384` tok（`>= 128K` 档）走 `LLAMA_SPARSE_UBATCH=31` + `PREFILL_CPU_SHARE=1.0` 稀疏热路径，零缓存清空，8K 小增量热轮 TTFT 降至 **`0.43–0.47s`**，工具调用回滚 TTFT 降至 **`0.51s`**。
3. **解码期循环检查点（`LLAMA_DECODE_CKPT=1`）**：在 `</think>`、`<tool_call>`、每 `2,048` 生成 token 与轮次结束时自动保存 71.5 MiB Gated DeltaNet 循环状态，彻底根治 Agent 重排工具参数键触发 26K token 全量回滚重算（`210s -> 0.51s`）。

### 第三步：GPU/CPU 硬件真并行与 Ada `sm_89` / Zen 4 专属内核

1. **Windows WDDM 硬件门铃 + 有界后台异步 `[UNP]` 晋升**：
   - `GGML_CUDA_WDDM_FLUSH=1` 在图提交尾调用 `cudaStreamQuery()` 立刻敲响 WDDM GPU 门铃，配合 Zero-Copy `CUDA_Host` 与 `LLAMA_OVERLAP_SHEXP`，让 GPU 缓存命中（`Split B`）与 8 核 Zen 4 CPU 缓存未命中（`Split C`）硬件真并行（+7.35%）。
   - `LLAMA_MOE_CACHE_ASYNC_PROMOTE=1`（全局队列上限 `16`、单组上限 `4`）让未锁页 `[UNP]` 热未命中本步直接走 CPU，由独立后台 CUDA 拷贝流在下一步前异步搬入显存，将同步 `unpin_up` 缺页卡顿从 **`15.8 ms/step`（冷突发 `292 ms`）彻底归零至 `0.00 ms/step`**。
2. **12 项 Ada Lovelace (`sm_89`, 24-SM) CUDA 内核优化**（详见 [`patches/MANIFEST.md`](patches/MANIFEST.md)）：
   - `GET_ROWS(kpool Q4_0) -> RESHAPE -> LIGHTNING_INDEXER` 融合直读 `Q4_0`（消除每步 `293 MB` `F32` 中间张量）+ `N_HEAD=4` FP16 Tensor Core `m16n8k16` MMA（229K Indexer 解码 **`3.86×`**、预填充 **`2.74×`**）；
   - `fattn.cu` 稀疏掩码扫表从 1 个单 Block 改为全 24 SM 32 分块向量化并行（224K 稀疏 FA 解码 **`3.39×`**，位级精确）；
   - L2 驻留 3-pass `11+11+10`-bit 融合基数 Top-K（229K 预填充 **`4.10×`**，解码 **`2.17×`**，精确 tie-break）；
   - `dflash2_conv` 9 算子融合（`180 -> 20` 核发射，**`7.35×`**，位级精确）+ 4 槽 `ctx_dft` `gf_res_prev` 图缓存分离（`-0.30 ms/step`）；
   - 针对 24-SM RTX 4060 校准 `MMQ-few`（稠密 `Q8_0` `hc_up` **`1.68×`**、`IQ4_XS` `ub=5`、原生 `MXFP4` Tensor Core、`IQ3_S` `ffn_down_exps` **`2.05×`**）与 `MOE_SHORT_K_RPB=8`（`1.21–1.31×`）；30/30 GDN 层融合（`PR #33868`）。
3. **Zen 4 AVX-512 / VNNI 融合 CPU MoE**：
   - `ggml_compute_forward_moe_ffn_fused` 将 `up + gate + swiglu + down + 加权归约` 融进单次线程屏障流程（7→3 屏障，H2D 缩小 8×，1.49× 提速），跳过空 CPU 分片（位级精确 `0.000000`）；
   - 全 5 类 GSQ-RCO 专家格式补齐 Zen 4 AVX-512 多列 `_nc` 核与 `VPOPCNTB`/`VPERMW`/VNNI 加速（`IQ2_XXS` `1.48×`、`IQ2_XS` `1.38×`、`Q4_K` `1.11×`、`IQ2_S/IQ3_XXS` `1.07×`，45/45 组合位误差 `0.0`），并经实测保留 `IQ3_S` 的 `g256` 实现。
4. **无损推测解码组合**：实测锁定 `dflash2-MXFP4`（`--spec-draft-sampling probabilistic --spec-draft-n-max 4`，比 `Q4_0` 快 `+23.1%` 且省 11 MiB，比 `Q8_0` 快 `+35%`），配合 `PR #33379` 保护回滚随机流。

### 第四步：根治 Windows 11 WDDM 两大隐蔽悬崖

1. **`batch-copy.cu:200` + `~6,336 MiB` 延迟锁页崩溃（`nvlddmkm 153`）**：
   - 在 16 GB Windows WDDM 上，常驻物理锁页上限仅 `~40–41%`（`~6,336 MiB`）。更致命的是 WDDM 的 `cudaHostRegister` 会**延迟到首次 DMA 才真正锁页**，导致注册误返 `cudaSuccess` 绕过回退分支，随后在 `batch-copy.cu:200` 拷贝 71.5 MiB 检查点时瞬间击穿上限引发 `CUDA_ERROR_OUT_OF_MEMORY + nvlddmkm 153`。
   - **根治**：在 `_WIN32` 默认禁用 `batch-copy.cu`（走可分页异步 `cudaMemcpyAsync`，新增锁页 `0 MiB` 且单次检查点反而从 `38–92 ms` 提速到 `25–31 ms`），同时源码级施加 `36%` RAM 硬上限并配置 `PIN_MAX_MIB=5200`、`PIN_MARGIN_MIB=2048` + 整层锁页，既远离崩溃线又保住 `>= 2 GiB` Standby 内存给视觉与检查点。
2. **Windows 11 DWM `~7,500 MiB` 静默显存换页悬崖**：
   - 消融实测发现：把显存峰值从 `7,463 MiB`（`c3100`）推高到 `7,577 MiB`（`c3220`）虽不会 OOM，但一旦越过 `~7,500 MiB` 桌面合成器预算线，WDDM 就会在后台静默向系统内存换页，导致中位步耗时反涨 **`+12.43 ms/step`（-18.8% 退化）**（[c3100](benchmarks/results/ablation_dwm_cliff_c3100_under.json) vs [c3220](benchmarks/results/ablation_dwm_cliff_c3220_over.json)）。因此弹性 KV 全档位强制留出 `64 MiB` DWM 缓冲，将峰值稳锁在 `7,429–7,495 MiB < 7,500 MiB`。

### 第五步：硬件 Roofline 核账（为什么在此收口）

对最终版 `12K` 稳态步耗时进行逐 `0.1 ms` 核账（源自 [`optimized_roofline_profile.json`](benchmarks/results/optimized_roofline_profile.json) `n=540`，`ub=5` DFlash-2 验证，总计 **`37.30 ms/step`**）：

| 耗时项 | 实测耗时 | 占比 | 硬件物理底板对照 |
|---|---:|---:|---|
| **GPU 骨架 + 缓存管理 (`wcopy / sel_sync`)** | `16.95 ms` | `45.4%` | `Split A` 实测 `12.88–14.5 ms` vs 理论 GDDR6 搬运底板 **`12.81 ms`（90–99.5% 带宽饱和）**；`plan/smap/pin_up ~1 ms` |
| **CPU MoE 未命中 (`cpu_moe`)** | `9.25–9.65 ms` | `25.9%` | 8 GB VRAM + 16 GB RAM 容量与 DDR5-5600 有效带宽硬约束（100K 档约 `18.5 ms`） |
| **DFlash-2 草稿 (`draft`)** | `3.67 ms` | `9.8%` | `200.6 MiB` 理论 `256 GB/s` 底板 `2.41 ms` + 5 层小核与 WDDM 发射开销 `1.26 ms` |
| **CUDA Graph 发射 (`gpu_launch`)** | `2.01 ms` | `5.4%` | Decode CUDA Graph 已 **100.0% 命中**；Windows WDDM 提交 81 分片固定开销（~`25 μs/次`） |
| **词表输出层 (`tgt_sync`)** | `1.89 ms` | `5.1%` | `output.weight` `418 MiB` 理论底板 **`1.63 ms`**（实测 `246 GB/s`，**96% GDDR6 峰值**） |
| **零拷贝激活交互 (`ocopy`)** | `1.80 ms` | `4.8%` | CPU↔GPU 路由/激活传递底板 |
| **N-gram + 验证 + 后处理 (`ple/spec_proc/post`)** | `1.10 ms` | `2.9%` | 38 GB NVMe N-gram 仅 `0.22–0.44 ms`；`unpin_up` 已降至 **`0.00 ms`** |

整个 GPU 侧剩余理论内核空间已不足 **`0.5 ms/step`（< 1.3%）**，全步超过 `85–90%` 为物理显存/内存带宽与 Windows WDDM 固定开销。若需进一步跨档提速，需改变外部硬件/OS 约束：切 Linux（去 WDDM 双悬崖，预计 `+12%–20%`）、升 32 GB 内存（全锁 11.55 GiB 专家并开启已内置的 `--kv-offload-sparse`，预计长文本 `+20%–35%`）或换 12/16 GB 显存 GPU（`100–150+ t/s`）。

---

## 4. 真实端到端长程实战（End-to-End Agentic Benchmarks）

### 4.1 逼近 256K 满窗：6 轮真实代码库审计 + Turn 6 本地执行校验（三引擎同题）

> **实验协议**（[`benchmarks/run_near256k_replay.py`](benchmarks/run_near256k_replay.py)）：逐轮载入本仓库 `llama.cpp` 真实 C++/CUDA 源码，让上下文自然爬升至满窗边缘，第 5 轮追加 `375` token 热增量，第 6 轮在近 256K 上下文下生成 Python 不变量校验脚本并在本地运行验证 `rc == 0`。三套引擎均在空闲 CPU 下完成全部 **6/6 硬门禁（`ALL_6_INVARIANTS_VERIFIED`, `0` 错误, `0` `nvlddmkm 153`, `0 MiB` 退出）**。
> *透明注记*：由于优化版补丁向被审计的 `llama.cpp` 源文件新增了实现代码，优化版该轮实际读入了 **`260,018` token（`99.19%` 满窗，比两套原版基线的 `~229K` 多出 `+30.9K` token）**，负载更重却依然大幅领先。

| 指标 | Official Stock `llama.cpp b13075` bare | Official `Strata v0.2.29` (`256K kv-grow+MTP`) | **Optimized Build** | 领先倍数 |
|---|---:|---:|---:|---|
| **启动耗时 / 峰值显存** | `13.02s` / `4,965 MiB` | `53.80s` / `6,991 MiB` *(+17 GB 重打包)* | **`10.61s` / `7,433 MiB`** (`99.2%` 满窗 `<7,500`) | 启动快 `5.1×` vs Strata |
| **实际峰值上下文（占 256K）** | `228,446` (`87.15%`) | `228,945` (`87.34%`) | **`260,018` (`99.19%`, +30.9K 负载!)** | 近满窗极限验证 |
| **6 轮总 Wall-Clock（不含启动）** | `1,610.17s` (`26.84 min`) | `612.67s` (`10.21 min`) | **`417.52s` (`6.96 min`)** | **`3.86×` Stock / `1.47×` Strata** |
| **加权平均 Decode TPS（全 6 轮）** | `12.28 t/s` | `23.93 t/s` | **`45.73 t/s`** | **`3.72×` Stock / `1.91×` Strata** |
| **T1 (`~39–48K`) Prefill / Decode** | `163.0` / `17.48 t/s` | `593.2` / `26.40 t/s` | **`1,163.6 t/s`** / **`36.33 t/s`** | Prefill `7.1×` / Decode `2.1×` Stock |
| **T2 (`~99–108K`) Prefill / Decode** | `190.0` / `14.73 t/s` | `583.6` / `26.20 t/s` | **`953.9 t/s`** / **`43.43 t/s`** | Decode `2.95×` Stock / `1.66×` Strata |
| **T4 (`~227–258K`) Prefill / Decode** | `179.0` / `10.92 t/s` | `495.3` / `21.70 t/s` | **`663.2 t/s`** / **`34.45 t/s`** | Decode `3.15×` Stock / `1.59×` Strata |
| **T5 (`227–258.6K` 热 375t) TTFT / 解码** | `5.75s` / `11.25 t/s` | **`3.24s`** / `23.70 t/s` | `5.13s` *(258.6K)* / **`48.58 t/s`** | Decode **`4.32×` Stock / `2.05×` Strata** |
| **T6 (`229–260K` 写校验脚本) TTFT / 解码** | `4.66s` / `11.01 t/s` | **`3.63s`** / `23.70 t/s` | `3.76s` *(260.0K)* / **`62.31 t/s`** | **满窗代码生成 `5.66×` Stock / `2.63×` Strata** |
| **Turn 6 本地执行 & 原始数据** | **PASS** · [JSON](benchmarks/results/e2e_near256k_stock_b13075.json) / [py](benchmarks/results/e2e_near256k_stock_b13075_verify.py) | **PASS** · [JSON](benchmarks/results/e2e_near256k_strata_v0.2.29.json) / [py](benchmarks/results/e2e_near256k_strata_v0.2.29_verify.py) | **PASS** · [JSON](benchmarks/results/e2e_near256k_optimized.json) / [py](benchmarks/results/e2e_near256k_optimized_verify.py) | 100% 原始可审计 |

### 4.2 真实 Agent 编码实战（`dsh --profile headless` SVG 动画生成）

> **实验协议**（[`benchmarks/run_e2e_pelican.py`](benchmarks/run_e2e_pelican.py)）：清空工作区（`%USERPROFILE%\Desktop\default`），启动生产脚本 [`scripts/start-gsq-256k.bat`](scripts/start-gsq-256k.bat)，通过真实 `dsh --profile headless`（`xhigh` 思考）执行端到端前端动画任务 `创建一个HTML，内容是SVG 绘制一个鹈鹕骑自行车的2D动画`。

- **结果（[`e2e_pelican_optimized.json`](benchmarks/results/e2e_pelican_optimized.json)，7/7 门禁全过）**：
  - **`dsh` 退出码 `0`**，总耗时 **`15.81 分钟`（`948.58s`）**，冷启动 `10.19s`；
  - `9` 轮真实交互共生成 **`51,849` output tokens**，KV 缓存命中率 **`92.66%`**，峰值上下文 `66,930`（`25.53%`）；
  - 全程加权解码 **`59.80 t/s`**（主生成轮 `T7` 连续输出 `47,932` token 稳跑 **`61.59 t/s`**），热轮小增量 TTFT 仅 **`0.45s` (`50t @ 15.8K`) / `0.67s` (`88t @ 15.1K`) / `0.81s` (`48t @ 63.8K`)**；
  - 创建 `50` 次解码期循环检查点，峰值显存 **`7,429 MiB`**，退出归零 `0 MiB`，`0` 报错 / `0` `nvlddmkm 153`，产出有效动画文件 `pelican-bicycle.html`（`14,666 B`，`99` 个 SVG 元素 + JS 动画）。

---

## 5. 零质量损失校验（Quality & Correctness Proof）

1. **`temp=0` 逐 token 确定性对标**：在同 CPU 量化精度对齐下（`cpu-share=1.0`，[`optimized_parity_101_cpu100.json`](benchmarks/results/optimized_parity_101_cpu100.json)），对标官方原版 `llama.cpp b13075` Golden（[`golden_stock_b13075.json`](benchmarks/results/golden_stock_b13075.json)）达成 **`101/101`（`100.0%`）逐 token 完全一致**（`top5_kl_mean = 0.000820`）；生产混跑下 CRT 数学（`4427`）、100K/200K 大海捞针、260K 6 项源码不变量校验脚本、原生视觉 OCR 全部 PASS（`top5_kl_mean = 0.000338`）。
2. **自定义内核位级校验**：所有位级精确内核（Zen 4 `quants.c` 45/45 组合、`SKIP_EMPTY_CPU_MOE`、`FA_FAST_COMPACT`、`TOP_K_MASK_SPLIT`、`dflash2_conv`、`MMQ-few` `EXACT-D1`、`MOE_SHORT_K_RPB=8`、弹性 KV D2D 扩容前后一致性）均通过独立 `bit_diff = 0` / 100% 一致性测试。
3. **无损推测解码**：DFlash-2 `MXFP4` 采用标准 Leviathan 拒绝采样（`--spec-draft-sampling probabilistic`），输出分布与单跑主模型数学等价。

---

## 6. 编译与复现步骤（Build & Reproduction）

### 6.1 获取源码并应用补丁

```powershell
# 1. 克隆 llama.cpp 并检出基线 commit aa16847 (b13056)
git clone https://github.com/ggml-org/llama.cpp.git D:\llm\src\llama.cpp
git -C D:\llm\src\llama.cpp checkout aa16847d7c49c1094d076dc8e1cdd2413b485a98

# 2. 在本仓库根目录应用完整补丁（63 文件：59 修改 + 4 新建 Q4_0 MMA FA 实例）
git -C D:\llm\src\llama.cpp apply (Resolve-Path .\patches\qwen4-zen4-full.patch)
```

> 所有补丁文件、CLI 开关与环境变量清单见 [`patches/MANIFEST.md`](patches/MANIFEST.md)。

### 6.2 Windows 混合编译（Zen 4 GCC 16.2 + MSVC CUDA 12.8 + CCCL 3.4.3）

```powershell
# Step A: 编译 CPU 宿主与 llama-server（务必 -DGGML_OPENMP=OFF，否则 2× 退化！）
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

# Step B: 在 VS 2022 Developer Prompt 中用 CUDA 12.8 + header-only CCCL 3.4.3 编译 sm_89 ggml-cuda.dll
cmake -S D:\llm\src\llama.cpp -B D:\llm\build-cuda -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CUDA=ON `
  -DGGML_CUDA_FA_ALL_QUANTS=OFF `
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" `
  -DCMAKE_CUDA_ARCHITECTURES="89" `
  -DCMAKE_CUDA_FLAGS="-I D:/llm/cccl-3.4.3/include" `
  -DCUDAToolkit_ROOT="D:/llm/cuda128"
cmake --build D:\llm\build-cuda --target ggml-cuda -j 8
```

将 `build-zen4` 产出的 `llama-server.exe`、`libllama*.dll`、`libmtmd.dll`、`ggml*.dll`（及 MSYS2 运行库）与 `build-cuda` 产出的 `ggml-cuda.dll` + CUDA 12.8 运行库放至同一目录（如 `D:\llm\qwen4\bin-zen4\`），按第 2.3 节将 4 个 GGUF 模型放入 `D:\llm\qwen4\models\GSQ-RCO\`，再将 [`scripts/start-gsq-256k.bat`](scripts/start-gsq-256k.bat) 复制到 `D:\llm\qwen4\` 后双击运行（或先 `set BASE_DIR=D:\llm\qwen4` 再运行），即可提供 Web UI、OpenAI `/v1` 与 Anthropic `/v1/messages`（含视觉与 `xhigh` 思考）服务。

### 6.3 复现评测

```powershell
# 1. 标准化 8 项综合基准（quality / warm_ttft / prefill / rollback / decode / vision / wddm_ckpt / needle）
python benchmarks/run_bench.py --preset prod --suites all

# 2. 近 256K 6 轮真实代码库审计与本地执行校验
python benchmarks/run_near256k_replay.py --engine optimized

# 3. 外部引擎 Strata v0.2.29 同套基准对照 / 真实 dsh 端到端评测
python benchmarks/run_strata_bench.py --help
python benchmarks/run_e2e_pelican.py --help
```

> 各项受控消融对比与全部失败/证伪方案记录见 [**`EXPERIMENTS_ZH.md`**](EXPERIMENTS_ZH.md)。
