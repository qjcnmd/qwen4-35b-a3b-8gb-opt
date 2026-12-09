#!/usr/bin/env python3
r"""
Track B: Near-256K (~225K-245K, ~86-94% ctx) Multi-Turn Real Codebase Audit & Verification Stress Test.

Ingests real C++/CUDA source files from D:\llm\src\llama.cpp across 6 prefix-preserving turns:
  Turn 1 (~44K)       : src/llama-moe-cache.cpp + ggml/src/ggml-cuda/batch-copy.cu
  Turn 2 (~105K)      : + src/llama-graph.cpp
  Turn 3 (~175K)      : + src/llama-context.cpp
  Turn 4 (~235K-242K) : + ggml-cuda/{fattn.cu, lightning-indexer.cu, top-k.cu} + src/models/qwen4exp.cpp
  Turn 5 (~238K-245K) : + ~200-token warm small-delta runtime telemetry turn (tests warm TTFT & TG at 90%+ ctx)
  Turn 6 (~240K+)     : emit self-contained Python verification script -> execute locally against D:\llm\src\llama.cpp

Supports 3 engines head-to-head with identical prompts, seeds, and timeouts:
  --engine r2_final      : Promoted D:\llm\qwen4\bin-zen4\ (exact start-gsq-256k.bat config)
  --engine strata        : Official Niko1221/Strata v0.2.29 / 0.1.77 (256K --kv q4_0 --kv-grow --mtp --spec 3)
  --engine stock_b13075  : Official ggml-org/llama.cpp b13075 bare (strongest unmodified llama.cpp baseline)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))
import run_bench as rb  # noqa: E402
import run_strata_bench as rsb  # noqa: E402

REPO_ROOT = Path(r"D:\llm\src\llama.cpp")
STOCK_BIN = r"D:\llm\baselines\llama-b13075\llama-server.exe"

# Exact Round-2 production env (kept for historical comparison)
R2_FINAL_ENV: dict[str, str] = {
    **rb.PROD_ENV,
    "GGML_CUDA_INDEXER_SMALL_TILE": "1",
    "GGML_CUDA_TOP_K_CUB_MAX_ROWS": "8",
    "LLAMA_LAYERWISE_MIN_TOKENS": "384",
    "LLAMA_SPARSE_UBATCH": "31",
    "LLAMA_LAYER_INP_RING": "1",
    "LLAMA_MOE_REDUCE_SPLIT": "1",
    "LLAMA_SCHED_SKIP_EMPTY_CPU_MOE": "1",
    "LLAMA_MOE_CACHE_PREFILL_CPU_SHARE": "1.0",
}

# Exact Round-3 production env (1:1 with promoted D:\llm\qwen4\start-gsq-256k.bat)
R3_FINAL_ENV: dict[str, str] = {
    **rb.PROD_ENV,
    "GGML_CUDA_WDDM_FLUSH": "1",
    "GGML_CUDA_INDEXER_SMALL_TILE": "1",
    "GGML_CUDA_TOP_K_CUB_MAX_ROWS": "1",
    "LLAMA_KV_GROW": "1",
    "LLAMA_LAYERWISE_MIN_TOKENS": "768",
    "LLAMA_SPARSE_UBATCH": "31",
    "LLAMA_LAYER_INP_RING": "1",
    "LLAMA_MOE_REDUCE_SPLIT": "1",
    "LLAMA_SCHED_SKIP_EMPTY_CPU_MOE": "1",
    "LLAMA_MOE_CACHE_PREFILL_CPU_SHARE": "1.0",
}

TURN_FILES: dict[int, list[str]] = {
    1: [
        "src/llama-moe-cache.cpp",
        "ggml/src/ggml-cuda/batch-copy.cu",
    ],
    2: [
        "src/llama-graph.cpp",
    ],
    3: [
        "src/llama-context.cpp",
    ],
    4: [
        "ggml/src/ggml-cuda/fattn.cu",
        "ggml/src/ggml-cuda/lightning-indexer.cu",
        "ggml/src/ggml-cuda/top-k.cu",
        "src/models/qwen4exp.cpp",
    ],
}


def load_files_bundle(rel_paths: list[str]) -> str:
    blocks = []
    for rel in rel_paths:
        p = REPO_ROOT / rel
        txt = p.read_text(encoding="utf-8", errors="replace")
        blocks.append(f"===== FILE: {rel} ({len(txt)} chars) =====\n{txt}\n===== END FILE: {rel} =====\n")
    return "\n".join(blocks)


def build_turn_prompts() -> list[dict[str, Any]]:
    t1_files = load_files_bundle(TURN_FILES[1])
    t2_files = load_files_bundle(TURN_FILES[2])
    t3_files = load_files_bundle(TURN_FILES[3])
    t4_files = load_files_bundle(TURN_FILES[4])

    t5_delta = (
        "[TOOL OUTPUT: runtime_probe_summary]\n"
        "Hardware: RTX 4060 Laptop 8 GB (7,956 MiB usable, Windows 11 WDDM), Ryzen 7 7840H, 16 GB DDR5-5600.\n"
        "Observed telemetry at 235K context (-c 262144, -ctk q4_0 -ctv q4_0, --moe-cache-mib 3100):\n"
        "- CUDA0 compute buffer = 165.99 MiB (down from 680.02 MiB)\n"
        "- CUDA0 layer_inp_dev = 40.00 MiB (5 layers, bf16, via LLAMA_LAYER_INP_BF16 / layer_inp_dev_alloc)\n"
        "- pin: pinned 4920.00 of 11548.00 MiB (PIN_MAX_MIB=5200, MARGIN=2048)\n"
        "- nvlddmkm Event ID 153 count = 0 after 61 decode checkpoints\n"
        "- Warm 71-token turn TTFT = 0.74s (vs 3.12s before warm sparse path)\n"
        "Question (answer concisely in 4 bullets): Referring back to Turn 1 (llama-moe-cache.cpp, batch-copy.cu), "
        "Turn 3 (llama-context.cpp), and Turn 4 (fattn.cu, top-k.cu), map each of the 5 telemetry lines above to the "
        "exact C++/CUDA function or env var that produces that behavior."
    )

    t6_prompt = (
        "Now emit ONE single self-contained Python 3 verification script inside a ```python ... ``` fenced code block "
        "(zero external packages, stdlib only) that opens the real source files under `D:\\llm\\src\\llama.cpp` "
        "(using raw strings `r'D:\\llm\\src\\llama.cpp'`) and asserts ALL 6 cross-file invariants we audited in Turns 1-4:\n"
        "1. `src/llama-moe-cache.cpp` contains `LLAMA_MOE_CACHE_PIN_MAX_MIB`, `LLAMA_MOE_CACHE_PREFILL_CPU_SHARE`, and `is_warm`.\n"
        "2. `src/llama-context.cpp` contains `LLAMA_LAYERWISE_MIN_TOKENS`, `LLAMA_SPARSE_UBATCH`, `LLAMA_LAYER_INP_BF16`, and `LLAMA_SCHED_SKIP_EMPTY_CPU_MOE`.\n"
        "3. `src/llama-graph.cpp` contains `LLAMA_MOE_REDUCE_SPLIT`.\n"
        "4. `ggml/src/ggml-cuda/fattn.cu` contains `GGML_CUDA_FA_Q4_DIRECT`.\n"
        "5. `ggml/src/ggml-cuda/lightning-indexer.cu` contains `GGML_CUDA_INDEXER_SMALL_TILE` and `ggml/src/ggml-cuda/top-k.cu` contains `GGML_CUDA_TOP_K_CUB_MAX_ROWS`.\n"
        "6. `src/models/qwen4exp.cpp` contains `attn_mix` and `ggml/src/ggml-cuda/batch-copy.cu` contains `cudaMemcpyAsync`.\n"
        "The script must print `PASS: <check>` for each check, print `ALL_6_INVARIANTS_VERIFIED` at the end, and exit with code 0 "
        "(or non-zero if any assertion fails). Keep the script clean and concise."
    )

    return [
        {
            "turn": 1,
            "label": "ingest_t1_moe_cache_and_wddm (~44K)",
            "max_tokens": 512,
            "content": (
                "You are auditing our optimized llama.cpp engine. Below are the Turn 1 source files.\n\n"
                f"{t1_files}\n"
                "In 5 concise bullets, summarize: (1) how `borrow_begin()` borrows tail VRAM groups, "
                "(2) how `is_warm()` checks cache fill, (3) how `PIN_MAX_MIB` protects Windows WDDM, and "
                "(4) what `batch-copy.cu` avoids on Windows WDDM."
            ),
        },
        {
            "turn": 2,
            "label": "ingest_t2_llama_graph (~105K)",
            "max_tokens": 512,
            "content": (
                "Turn 2 adds `src/llama-graph.cpp`.\n\n"
                f"{t2_files}\n"
                "In 4 concise bullets, explain how `LLAMA_MOE_REDUCE_SPLIT` in `llama-graph.cpp` interacts with "
                "Turn 1's `llama-moe-cache.cpp` CPU/GPU split, and how `llama-graph.cpp` references `layer_inp_dev`."
            ),
        },
        {
            "turn": 3,
            "label": "ingest_t3_llama_context (~175K)",
            "max_tokens": 512,
            "content": (
                "Turn 3 adds `src/llama-context.cpp`.\n\n"
                f"{t3_files}\n"
                "In 4 concise bullets, explain how `lw_enabled()` / `lw_min_tokens()` in `llama-context.cpp` uses "
                "Turn 1's `moe_cache->is_warm()` plus `LLAMA_LAYERWISE_MIN_TOKENS`, `LLAMA_SPARSE_UBATCH`, and "
                "`LLAMA_SCHED_SKIP_EMPTY_CPU_MOE`, and how `LLAMA_LAYER_INP_BF16` shrinks `layer_inp_dev_alloc`."
            ),
        },
        {
            "turn": 4,
            "label": "ingest_t4_cuda_and_qwen4exp (~235K-242K)",
            "max_tokens": 512,
            "content": (
                "Turn 4 adds the CUDA FlashAttention/Indexer/TopK kernels and `qwen4exp.cpp`.\n\n"
                f"{t4_files}\n"
                "In 5 concise bullets connecting Turns 1-4, summarize how `GGML_CUDA_FA_Q4_DIRECT`, "
                "`GGML_CUDA_INDEXER_SMALL_TILE`, `GGML_CUDA_TOP_K_CUB_MAX_ROWS`, and `qwen4exp.cpp`'s `attn_mix` "
                "DFlash-2 tap work together with Turn 1-3's MoE cache and layer-wise prefill."
            ),
        },
        {
            "turn": 5,
            "label": "warm_small_delta_at_235k (~200 tok delta)",
            "max_tokens": 512,
            "content": t5_delta,
        },
        {
            "turn": 6,
            "label": "codegen_and_local_exec_verify_at_240k",
            "max_tokens": 3072,
            "content": t6_prompt,
        },
    ]


def extract_python_block(text: str) -> str | None:
    m = re.search(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    m2 = re.search(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip() + "\n"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Track B Near-256K Real Codebase Audit Head-to-Head")
    ap.add_argument("--engine", choices=["optimized", "r3_final", "r2_final", "strata", "stock_b13075"], required=True)
    ap.add_argument("--turn-timeout", type=float, default=600.0, help="Per-turn HTTP timeout in seconds")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_map = {
        "optimized": "near256k_optimized",
        "r3_final": "near256k_r3_final",
        "r2_final": "near256k_r2_final",
        "strata": "near256k_strata_v0.2.29",
        "stock_b13075": "near256k_stock_b13075_bare",
    }
    run_id = f"{tag_map[args.engine]}_{ts}"
    res_dir = Path(rb.DEFAULT_RESULTS_DIR)
    res_dir.mkdir(parents=True, exist_ok=True)
    srv_log = res_dir / f"{run_id}.server.log"
    eng_log = res_dir / f"{run_id}.engine.log"
    json_path = res_dir / f"{run_id}.json"
    verify_py = res_dir / f"{run_id}_verify.py"

    stray = rb.list_stray_servers()
    if stray:
        raise RuntimeError(f"Stray server processes before Track B: {stray}")
    pre_vram = rb.get_vram_used_mib()
    if pre_vram > 64:
        raise RuntimeError(f"GPU not clean before Track B: {pre_vram} MiB")

    run_start_dt = dt.datetime.now()
    gpu_before = rb.get_gpu_info()
    print(f"=== Track B ({args.engine}): {run_id} (timeout={args.turn_timeout}s/turn) ===", flush=True)

    vram_mon = rb.VramMonitor(interval_s=0.15)
    vram_mon.start()

    llama_srv: rb.ServerManager | None = None
    strata_proc: subprocess.Popen[Any] | None = None
    strata_fp: Any = None
    boot_s = 0.0
    idle_vram = -1
    fatal_error: str | None = None
    turns_out: list[dict[str, Any]] = []
    verify_exec: dict[str, Any] = {"ran": False, "passed": False}

    try:
        if args.engine in ("optimized", "r3_final", "r2_final"):
            cli_args = rb.build_prod_args(rb.DEFAULT_MODEL, rb.DEFAULT_DRAFT, rb.DEFAULT_MMPROJ, "127.0.0.1", args.port, 262144)
            env_use = R3_FINAL_ENV if args.engine in ("optimized", "r3_final") else R2_FINAL_ENV
            llama_srv = rb.ServerManager(rb.DEFAULT_PROD_BIN, cli_args, env_use, srv_log, "127.0.0.1", args.port)
            llama_srv.start()
            boot_s, idle_vram = llama_srv.boot_time_s, llama_srv.idle_vram_mib
            client: rb.BenchClient = rb.BenchClient("127.0.0.1", args.port, timeout_s=args.turn_timeout)
        elif args.engine == "stock_b13075":
            cli_args = rb.build_stock_bare_args(rb.DEFAULT_MODEL, rb.DEFAULT_MMPROJ, "127.0.0.1", args.port, 262144)
            llama_srv = rb.ServerManager(STOCK_BIN, cli_args, {}, srv_log, "127.0.0.1", args.port)
            llama_srv.start()
            boot_s, idle_vram = llama_srv.boot_time_s, llama_srv.idle_vram_mib
            client = rb.BenchClient("127.0.0.1", args.port, timeout_s=args.turn_timeout)
        elif args.engine == "strata":
            cfg_path = rsb.STRATA_WORK / f"cfg_{run_id}.json"
            rsb.build_strata_config(cfg_path, eng_log, ctx=262144, kv_mode="kv-grow", use_mtp=True, port=args.port)
            strata_fp = srv_log.open("w", encoding="utf-8", errors="replace")
            t0 = time.perf_counter()
            strata_proc = subprocess.Popen(
                [
                    str(rsb.STRATA_PY), "-m", "serve.server",
                    "--engine", "strata",
                    "--config", str(cfg_path),
                    "--host", "127.0.0.1",
                    "--port", str(args.port),
                    "--no-api-key",
                    "--offline",
                ],
                stdout=strata_fp,
                stderr=subprocess.STDOUT,
                cwd=str(rsb.STRATA_ROOT),
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            )
            ready = False
            while time.perf_counter() - t0 < 180.0:
                if strata_proc.poll() is not None:
                    raise RuntimeError(f"Strata exited early with rc={strata_proc.returncode}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2.0) as r:
                        if r.status == 200:
                            b = json.loads(r.read().decode("utf-8", errors="replace"))
                            if b.get("status") in ("ok", "ready") or b.get("ready") is True:
                                ready = True
                                break
                except Exception:
                    pass
                time.sleep(0.5)
            if not ready:
                raise TimeoutError("Strata did not become healthy in 180s")
            boot_s = round(time.perf_counter() - t0, 2)
            time.sleep(1.0)
            idle_vram = rb.get_vram_used_mib()
            client = rsb.StrataClient("127.0.0.1", args.port, timeout_s=args.turn_timeout)
        else:
            raise ValueError(args.engine)

        print(f"[server] {args.engine} ready in {boot_s:.2f}s | idle_vram={idle_vram} MiB", flush=True)

        turn_specs = build_turn_prompts()
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You are a principal C++/CUDA systems engineer auditing a custom llama.cpp inference engine. "
                    "Be concise, cite exact symbol names and env vars from the files provided across all turns."
                ),
            }
        ]

        for spec in turn_specs:
            vram_mon.reset_section()
            messages.append({"role": "user", "content": spec["content"]})
            t_req = time.perf_counter()
            try:
                resp = client.stream_chat_completion({
                    "model": rb.MODEL_ALIAS,
                    "messages": messages,
                    "temperature": 1.0 if spec["turn"] < 6 else 0.0,
                    "top_p": 0.95 if spec["turn"] < 6 else 1.0,
                    "top_k": 20 if spec["turn"] < 6 else 1,
                    "min_p": 0.0,
                    "seed": 42 + spec["turn"],
                    "max_tokens": spec["max_tokens"],
                })
                st = rb.summarize_timings(resp)
                content = resp.get("content") or ""
                reasoning = resp.get("reasoning_content") or ""
                ctx_tot = st["cache_n"] + st["prompt_n"] + st["predicted_n"]
                rec = {
                    "turn": spec["turn"],
                    "label": spec["label"],
                    "status": "ok",
                    "ctx_tokens_end": ctx_tot,
                    "ctx_pct_of_256k": round(100.0 * ctx_tot / 262144.0, 2),
                    "peak_vram_mib": vram_mon.get_section_peak(),
                    "content_chars": len(content),
                    "reasoning_chars": len(reasoning),
                    "content_preview": content[:400],
                    **st,
                }
                turns_out.append(rec)
                print(
                    f"  [T{spec['turn']}] ctx={ctx_tot:6d} ({rec['ctx_pct_of_256k']:5.1f}%) "
                    f"cache={st['cache_n']:6d} ({st['cache_hit_pct']:5.1f}%) pp={st['prompt_n']:6d} "
                    f"ttft={st['client_ttft_s']}s ({st['prompt_tok_s']:6.1f} t/s) "
                    f"tg={st['decode_tok_s']:5.2f} t/s (n={st['predicted_n']}, acc={st['draft_accept_pct']}%) "
                    f"vram={rec['peak_vram_mib']}",
                    flush=True,
                )
                # Preserve exact assistant turn in history (without reasoning to mirror standard coding clients,
                # OR keep content cleanly so KV prefix matches through prior turns)
                messages.append({"role": "assistant", "content": content or "Acknowledged."})

                # Turn 6: extract and locally execute Python verification script
                if spec["turn"] == 6:
                    code = extract_python_block(content)
                    if not code and reasoning:
                        code = extract_python_block(reasoning)
                    if code:
                        verify_py.write_text(code, encoding="utf-8")
                        p = subprocess.run(
                            [sys.executable, str(verify_py)],
                            capture_output=True,
                            text=True,
                            timeout=30,
                        )
                        verify_exec = {
                            "ran": True,
                            "script_path": str(verify_py),
                            "exit_code": p.returncode,
                            "stdout": (p.stdout or "")[:1500],
                            "stderr": (p.stderr or "")[:1000],
                            "all_6_marker": ("ALL_6_INVARIANTS_VERIFIED" in (p.stdout or "")),
                            "passed": (p.returncode == 0 and "ALL_6_INVARIANTS_VERIFIED" in (p.stdout or "")),
                        }
                        print(f"  [T6 EXEC] rc={p.returncode} passed={verify_exec['passed']} stdout={verify_exec['stdout'][:250]!r}", flush=True)
                    else:
                        verify_exec = {"ran": False, "passed": False, "reason": "No Python fenced code block found in Turn 6 output"}
                        print(f"  [T6 EXEC] FAILED: {verify_exec['reason']}", flush=True)
            except Exception as exc:
                wall_fail = round(time.perf_counter() - t_req, 2)
                err_msg = f"{type(exc).__name__}: {exc}"
                turns_out.append({
                    "turn": spec["turn"],
                    "label": spec["label"],
                    "status": "error",
                    "error": err_msg,
                    "wall_s_until_error": wall_fail,
                    "peak_vram_mib": vram_mon.get_section_peak(),
                })
                fatal_error = f"Turn {spec['turn']} failed after {wall_fail}s: {err_msg}"
                print(f"  [T{spec['turn']} ERROR] {fatal_error}", file=sys.stderr, flush=True)
                break
    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
        print(f"[FATAL] {fatal_error}", file=sys.stderr, flush=True)
    finally:
        if llama_srv is not None:
            llama_srv.stop()
        if strata_proc is not None:
            rsb.kill_strata_tree(strata_proc)
        if strata_fp is not None:
            strata_fp.flush()
            strata_fp.close()
        vram_mon.stop()
        time.sleep(2.0)

    post_vram = rb.get_vram_used_mib()
    nv_ev = rb.count_nvlddmkm_153(run_start_dt)
    peak_vram = vram_mon.global_peak

    err_lines: list[str] = []
    for lp in (srv_log, eng_log):
        if lp.exists():
            for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                if any(p.search(ln) for p in rb.ERROR_PATTERNS):
                    err_lines.append(ln[:300])

    ok_turns = [t for t in turns_out if t.get("status") == "ok"]
    tot_pp_n = sum(t.get("prompt_n", 0) for t in ok_turns)
    tot_cache_n = sum(t.get("cache_n", 0) for t in ok_turns)
    tot_pred_n = sum(t.get("predicted_n", 0) for t in ok_turns)
    tot_pred_ms = sum(t.get("predicted_ms", 0.0) for t in ok_turns)
    tot_wall_s = round(sum(t.get("client_wall_s") or 0.0 for t in ok_turns), 2)
    peak_ctx = max((t.get("ctx_tokens_end", 0) for t in ok_turns), default=0)

    agg = {
        "turns_completed": len(ok_turns),
        "turns_total": 6,
        "total_wall_s": tot_wall_s,
        "peak_ctx_tokens": peak_ctx,
        "peak_ctx_pct_of_256k": round(100.0 * peak_ctx / 262144.0, 2),
        "total_prompt_new_tokens": tot_pp_n,
        "total_prompt_cached_tokens": tot_cache_n,
        "kv_cache_hit_pct": round(100.0 * tot_cache_n / max(1, tot_cache_n + tot_pp_n), 2),
        "total_predicted_tokens": tot_pred_n,
        "weighted_decode_tok_s": round(1000.0 * tot_pred_n / tot_pred_ms, 2) if tot_pred_ms > 0 else 0.0,
        "turn5_warm_235k_ttft_s": next((t.get("client_ttft_s") for t in ok_turns if t["turn"] == 5), None),
        "turn5_warm_235k_decode_tok_s": next((t.get("decode_tok_s") for t in ok_turns if t["turn"] == 5), None),
        "turn6_verify_passed": bool(verify_exec.get("passed")),
    }

    gates = {
        "all_6_turns_completed": (len(ok_turns) == 6 and fatal_error is None),
        "turn6_local_exec_passed": bool(verify_exec.get("passed")),
        "vram_under_cap": (0 < peak_vram <= rb.VRAM_GATE_MIB),
        "post_vram_zero": (post_vram == 0),
        "zero_nvlddmkm_153": (nv_ev.get("count") == 0),
        "zero_server_log_errors": (len(err_lines) == 0),
    }

    report = {
        "run_id": run_id,
        "track": "Track B - Near-256K Multi-Turn Real Codebase Audit & Verification",
        "engine": args.engine,
        "timestamp_start": run_start_dt.isoformat(),
        "timestamp_end": dt.datetime.now().isoformat(),
        "host_env": {"gpu_pre": gpu_before},
        "lifecycle": {
            "pre_vram_mib": pre_vram,
            "boot_time_s": boot_s,
            "idle_vram_mib": idle_vram,
            "peak_vram_mib": peak_vram,
            "vram_gate_mib": rb.VRAM_GATE_MIB,
            "post_vram_mib": post_vram,
            "nvlddmkm_153": nv_ev,
        },
        "aggregate": agg,
        "turns": turns_out,
        "turn6_verification": verify_exec,
        "fatal_error": fatal_error,
        "gates": gates,
        "overall_pass": all(gates.values()),
        "server_log_path": str(srv_log),
        "error_lines": err_lines[:20],
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Track B Summary ({run_id}) ===", flush=True)
    print(f"JSON   : {json_path}", flush=True)
    print(f"Agg    : {agg}", flush=True)
    print(f"VRAM   : pre={pre_vram} idle={idle_vram} peak={peak_vram}/{rb.VRAM_GATE_MIB} post={post_vram} MiB | nvlddmkm_153={nv_ev['count']}", flush=True)
    print(f"Gates  : {'PASS' if report['overall_pass'] else 'FAIL'} -> {gates}", flush=True)
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
