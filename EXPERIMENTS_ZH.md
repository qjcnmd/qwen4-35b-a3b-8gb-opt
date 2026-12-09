# 受控消融与负结果记录（`EXPERIMENTS_ZH.md`）

<p align="center">
  <a href="EXPERIMENTS.md">English</a> | <strong>简体中文</strong>
</p>

本文档按**工程子系统**记录本项优化中关键的正向受控消融（ON vs OFF）以及所有在 RTX 4060 Laptop 8 GB VRAM + Ryzen 7 7840H + 16 GB DDR5-5600（Windows 11 WDDM）上**实测失败或被证伪的方向**。所有引用的原始 JSON 均保留在 [`benchmarks/results/`](benchmarks/results/) 中。

---

## 1. 关键子系统受控消融（Controlled Ablations）

| 子系统 / 改动 | 受控对照（OFF vs ON） | 实测收益（同主机空闲 CPU） | 原始 JSON 证据 |
|---|---|---|---|
| **1. 纯 GPU 原地弹性 `--kv-grow` (`INIT=65536`)** | 固定 256K (`c3100`, 静态占 `1,800 MiB` KV) vs 弹性 `64K→131K→256K→64K` (`64K` 档 `4,379 MiB` MoE) | `64K` 以内 MoE 缓存 **`+1,281 MiB`**、`131K` 档 **`+828 MiB`**；`0–64K` 零重分配；`5turn` 达 **`60.48 t/s`**、`rollback T2` **`72.11 t/s`**、`CRT` **`89.35 t/s`**、`100K` 步耗时降 **`-13%~-23%`**；全程峰值 **`<= 7,495 MiB`**（`0` 额外主机内存） | [opt](benchmarks/results/optimized_full_suite.json) / [lifecycle](benchmarks/results/ablation_elastic_kv_grow_lifecycle.json) |
| **2. Ada `sm_89` CUDA 内核集（Indexer 融合/MMA + FA 24-SM 压表 + Radix Top-K + `MMQ-few` + `dflash2_conv`）** | CUDA 优化关 vs 开（同弹性 KV、同 `SKIP_PREFETCH=0`） | 独立微基准：Indexer `3.86×` dec / `2.74×` pp、FA 压表 `3.39×`、Radix Top-K `4.10×` pp / `2.17×` dec、`dflash2_conv` `7.35×`、`IQ3_S down` `2.05×`、`hc_up Q8_0` `1.68×`；端到端 `sel_sync` **`-2.36 ms/step`**、`draft` **`-0.35 ms/step`**、`200K` prefill **`-10.2s`**、`101/101` 精确一致 | [cuda-off](benchmarks/results/ablation_ada_cuda_kernels_off.json) / [cuda-on](benchmarks/results/optimized_roofline_profile.json) / [parity](benchmarks/results/optimized_parity_101_cpu100.json) |
| **3. 有界后台异步 `[UNP]` 解码晋升（`ASYNC_PROMOTE=1`, `MAX_QUEUE=16`）** | `ASYNC_PROMOTE=0` vs `1` | 彻底消除同步 `unpin_up` 缺页卡顿（**`15.8 ms` / 冷突发 `292 ms -> 0.00 ms/step`**）；独立 A/B `12K_xhigh` **`-4.50 ms/step`**、`12K_t0` **`-4.59 ms/step`** | [async-off](benchmarks/results/ablation_async_promote_off.json) / [async-on](benchmarks/results/ablation_async_promote_on.json) / [profile](benchmarks/results/optimized_roofline_profile.json) |
| **4. 暖缓存自适应 `LLAMA_LAYERWISE_MIN_TOKENS`（`768` @ `<=64K` / `384` @ `>=128K`）** | 原版 `32` vs `384` vs `768` | 8K 热轮 `21/33/524` tok 降至 **`0.43 / 0.47 / 2.67s`**（`524t -23.5%`），工具回滚降至 **`0.51s`** 且零 MoE 缓存清空；冷启动 `CRT` 仍走快速 `LW-2`（`4.81s`） | [lw768](benchmarks/results/ablation_lw_min_tokens_768.json) / [opt](benchmarks/results/optimized_full_suite.json) |
| **5. `LLAMA_LAYER_INP_RING=1` (`-120 MiB`) 退回 Win11 DWM 悬崖下方** | `--moe-cache-mib 3220` (`peak 7,577`) vs `3100` (`peak 7,463`) | 少塞 `120 MiB` MoE 缓存反而使中位步耗时**暴降 `-12.43 ms/step`**（`61.09 -> 48.66 ms`）、`12K` 热态解码反涨 **`+23.2%`**（`40.66 -> 50.09 t/s`） | [under](benchmarks/results/ablation_dwm_cliff_c3100_under.json) / [over](benchmarks/results/ablation_dwm_cliff_c3220_over.json) |
| **6. `dflash2-MXFP4` 替换 `Q4_0` / `Q8_0` 草稿模型** | `Q4_0` vs `Q8_0` vs `MXFP4`（无损概率采样） | `MXFP4` 较 `Q4_0` 省 11 MiB 且热解码 **`+23.1%`**（`44.38 -> 54.65 t/s`），较 `Q8_0`（多占 189 MiB 迫使削减 MoE 缓存）快 **`+35%`** | 详见下节负结果 #6 |
| **7. Zen 4 AVX-512 融合 CPU MoE + 归约 + `VPOPCNTB`/`VPERMW` 量化核** | 原版分立 CPU 算子 vs 融合 4 算子 + 归约 + 空分片跳过 + `LLAMA_CPU_R3_QUANTS=1` | CPU MoE 融合提速 `1.49×`；`IQ2_XXS` `1.48×`、`IQ2_XS` `1.38×`、`Q4_K` `1.11×`、`IQ2_S/IQ3_XXS` `1.07×`（45/45 位误差 `0.0`）；归约 + 空分片跳过再省 `-1.81 ms/step`（`0.000000` 位级精确） | [parity](benchmarks/results/optimized_parity_101_cpu100.json) / [opt](benchmarks/results/optimized_full_suite.json) |

---

## 2. 负结果与被证伪假说清单（Negative Results & Lessons Learned）

所有以下方案均经真实硬件实测并明确淘汰或禁用，作为 8 GB VRAM + 16 GB RAM Windows 平台调优的避坑参考：

| # | 尝试 / 假说 | 预期动机 | 实测结果与根因证伪 | 最终处理 |
|---|---|---|---|---|
| **1** | **原版 `llama.cpp b13075` 直接开 `+DFlash-2` / `+MTP`** | 官方已自带 DFlash-2 与 MTP 支持 | 无 `PR #33695` 与显存/IO 协同优化时，5-token 验证触达 3× 专家并在 16 GB 内存抖动：`+DFlash-2` 跌至 `11.73–12.81 t/s`（[c2000](benchmarks/results/baseline_stock_b13075_dflash2_c2000.json) / [c0](benchmarks/results/baseline_stock_b13075_dflash2_c0.json)），`+MTP` 跌至 `9.86 t/s` 且显存越界 `7,755 MiB`（[mtp](benchmarks/results/baseline_stock_b13075_mtp.json)），均慢于裸跑 `16.81 t/s`。 | 仅作未改版对照记录 |
| **2** | **把省出的 `120 MiB` 塞回 `--moe-cache-mib 3180 / 3220`** | MoE 显存缓存越大命中率越高，解码应更快 | 跨过 **`~7,500 MiB`** 触发 **Windows 11 DWM 静默显存换页悬崖**，`c3220`（`peak=7,577 MiB`）较 `c3100`（`7,463 MiB`）中位步耗时反增 **`+12.43 ms/step`**、解码暴跌 **`-18.8%`**（[over](benchmarks/results/ablation_dwm_cliff_c3220_over.json) vs [under](benchmarks/results/ablation_dwm_cliff_c3100_under.json)）。 | **严禁越过 7,500 MiB；全档位留 `64 MiB` DWM 缓冲** |
| **3** | **16 GB 内存启用 `--kv-offload-sparse`（`c4450–4650`）** | 把 `1,440 MiB` 256K KV 移至 `CUDA0_Mapped` 以扩充 MoE 显存至 4.5 GiB | 稳定性 100% 通过（`0` 报错、100K PASS），但在 16 GB Windows WDDM `5,200 MiB` 锁页天花板下，扣除 `1.44 GiB` KV 迫使锁页 MoE 缩至 `~3.6 GiB` 且 KV 争抢 PCIe，导致 12K/100K prefill 暴跌 **`-36% ~ -46%`**（`1,119 -> 601 t/s`）、步耗时反增 **`+8.9 ms`**（[sparse-kv](benchmarks/results/ablation_sparse_kv_16gb_negative.json)）。 | **16 GB 默认禁用（改用纯 GPU 弹性 `--kv-grow`；保留供 `>=32 GB` 机器选配）** |
| **4** | **`PIN_FREE_MARGIN_MIB=1024` 激进锁页（`5,002 MiB`）** | 多锁 `+750 MiB` 专家可减少 `[UNP]` 缺页 | 在 16 GB 机器上仅剩 `1.06 GiB` 空闲 RAM，随后加载 `mmproj` (`0.86 GiB`) + 视觉推理 (`1.1 GiB`) + 检查点 (`0.49 GiB`) 迫使 Windows 驱逐 Standby 缓存并引发 WDDM 抖动，使紧接的 `200K` 解码从 `45.26` 崩跌至 **`18.05 t/s`**（[pin1024](benchmarks/results/ablation_pin_margin1024_upfront_grow_negative.json)）。 | **恢复 `PIN_FREE_MARGIN_MIB=2048` + 限制异步晋升队列上限 `16/4`** |
| **5** | **启动预填充前一次性提前扩容 `0 -> 256K` (`ensure_capacity`)** | 避免长文本中途多次 D2D 扩容 | 提前把 MoE 缓存缩到 `3,036 MiB` 且把 `reserve_ub` 提前砍到 `128`，损失了 `0..131K` 阶段的 `ub=512/256` 高吞吐，导致 `100K/200K` prefill 反慢 **`+2.3s / +7.1s`**（[upfront](benchmarks/results/ablation_pin_margin1024_upfront_grow_negative.json) vs [lifecycle](benchmarks/results/ablation_elastic_kv_grow_lifecycle.json)）。 | **移除提前跳转；自然 `64K -> 131K -> 256K` 阶梯扩容** |
| **6** | **弹性初始档设为 `32K` (`INIT=32768`)** | 32K 比 64K 多 223 MiB MoE 缓存 | 多轮会话（`10K->50K`）跨越 32K 触发中途扩容清缓存，拖慢 `5turn T4` 与 `vision`（`7.88 -> 9.48s`）。改为 **`INIT=65536`** 后，整个 `0–64K` 零重分配、零清缓存，综合速度反升。 | **默认 `LLAMA_KV_GROW_INIT=65536`** |
| **7** | **`LLAMA_SCHED_SKIP_PREFETCH=1`** | 跳过 `skip_cpu` 层的 D2H `prefetch_inputs` | 将 `prefetch_inputs` 挪到 `wcopy(sel_sync)` 之后，破坏了非跳过层 D2H 与 GPU `Split A` 的重叠，成对剖面实测 `ocopy` 与 `gpu_launch` 反增 **`+1.1 ~ +1.6 ms/step`**（[skip-on](benchmarks/results/ablation_skip_prefetch_on_negative.json) vs [skip-off](benchmarks/results/optimized_roofline_profile.json)）。 | **默认关闭 (`0`)** |
| **8** | **`GGML_CUDA_WDDM_FLUSH=2`（仅在 MoE 分片刷新门铃）** | 减少 81 次 `cudaStreamQuery()` 中的一半调用 | 端到端 3/4 负载反慢 **`+2.3 ~ +3.8 ms/step`**（`rollback T1/T2` `+6–8.5%`、`12K_xh` `+5.6%`，[wddm2](benchmarks/results/ablation_wddm_flush2_negative.json)），表明 WDDM 提前冲刷 `Split A` 指令队列本身有益。 | **锁定 `GGML_CUDA_WDDM_FLUSH=1`** |
| **9** | **热态 `[UNP]` 批量填充改走 `O_DIRECT`（`fills >= 2`）** | 避免 `mmap` 同步页错误 | 冷启动有效，但热态下用 `2.36 GB/s` SSD 直读替掉了 `7.8 GB/s` OS Standby 缓存，使热态稳态解码退化 **`+3.0 ~ +4.1 ms/step`**（[async-off](benchmarks/results/ablation_async_promote_off.json)）。 | **严格限定 `COLD_UNP_DIO` 仅在 `was_cold` (`n_filled < n_slots`) 触发** |
| **10** | **Zen 4 上用标量 L1D 加载替换 `IQ3_S` 的 `vpgatherdd` + 4 行批处理** | Zen 4 微码 `vpgatherdd` 理论延迟高 | 7840H 实测现有 `2× _mm256_i32gather_epi32` (`g256`) 在 `nc=4` 下比标量加载还快 **`+11%`**（`244 vs 271 ns`），且 4 行批处理发生寄存器溢出退化至 `0.71–0.90×`。 | **保留 `IQ3_S` `g256`，仅把 `VPOPCNTB`/`VPERMW` 落在经实测提速的其余 5 类格式** |
| **11** | **非顺序锁页策略（`PIN_ORDER=1 / 2`）** | 逆序或大层优先锁页以均衡后半段缺页 | `12K` 实测中位步耗时从 `48.66 ms` 恶化至 **`56.57 ms` (`+7.91 ms`)**（[rev1](benchmarks/results/ablation_pin_order_rev1_negative.json) vs [seq0](benchmarks/results/ablation_pin_order_seq0.json)）。 | **删除死代码，保持顺序锁页** |
| **12** | **MinGW `GGML_OPENMP=ON` 构建** | CMake 默认开启 OpenMP | 与 `-C 0x5555 --poll 100` 下 `ggml_threadpool` 严重抢核，CPU MoE 步耗时从 `61 ms` 暴涨至 `111.7 ms`（**2× 退化**）。 | **严格强制 `-DGGML_OPENMP=OFF`** |
| **13** | **Zen 4 SMT 超线程（`-t 12` / `-t 16`）** | 微基准下多线程吞吐更高 | 全模型端到端时争抢 L1/L2 与 8 核 AVX-512 端口，12K 热解码从 `44.38` 退化至 `40.56 t/s`（`cpu_moe` `17.2 -> 27.6 ms`）。 | **锁定物理核 `-t 8 -C 0x5555`** |
| **14** | **过大推测深度 (`n_max >= 5`) / `DFlash-2 Q8_0` / `TOP_P=0.95` / `-ub 1024`** | 提高单步接受数或减少 prefill ubatch 数 | `n_max=5` 多触达 ~45% CPU 专家使步耗时飙至 `99.2 ms`；`Q8_0` 多占 189 MiB 显存反慢 `-26%`；`TOP_P=0.95` 反慢 `-26.1%`；`-ub 1024` 触发 `305 MiB` `IM2COL` 迫使削减 MoE 缓存令解码跌 `-11.8%`。 | **锁定 `dflash2-MXFP4`, `n_max=4`, `TOP_P=0.0`, `-b 8192 -ub 512`** |
| **15** | **全局 `DIRECT_IO=1` & `batch-copy.cu`（Windows WDDM）** | 全程绕过 OS 页缓存；批量锁页拷贝检查点 | `DIRECT_IO=1` 让 decode 失去 OS Standby 缓存跌至 `26.3 t/s`；`batch-copy.cu` 在 `6,336 MiB` WDDM 锁页红线触发 `nvlddmkm 153` 崩溃。 | **改为 `DIRECT_IO=2`（仅 prefill）并在 `_WIN32` 默认禁用 `batch-copy.cu`** |
