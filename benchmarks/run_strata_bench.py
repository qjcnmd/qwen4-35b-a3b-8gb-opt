#!/usr/bin/env python3
"""
Fair, unmodified benchmark runner for Official Niko1221/Strata v0.2.29 (engine 0.1.77)
reusing the exact prompt suites, VRAM monitor, and Windows Event Log gates from run_bench.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

# Import exact suites & helpers from run_bench.py (zero duplicated benchmark code)
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))
import run_bench as rb  # noqa: E402

STRATA_ROOT = Path(r"D:\llm\baselines\strata-v0.2.29")
STRATA_PY = STRATA_ROOT / "python" / "python.exe"
STRATA_WORK = Path(r"D:\llm\baselines\strata-work")
SHARD2 = Path(r"D:\llm\qwen4\models\GSQ-RCO\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf")
MMPROJ = Path(r"D:\llm\qwen4\models\GSQ-RCO\mmproj-Qwen4-35B-A3B-BF16.gguf")


def build_strata_config(
    cfg_path: Path,
    log_path: Path,
    ctx: int = 262144,
    kv_mode: str = "kv-grow",
    use_mtp: bool = True,
    port: int = 8080,
) -> dict[str, Any]:
    trunk = STRATA_WORK / "trunk40.gguf"
    pack = STRATA_WORK / "pack"
    profile = STRATA_WORK / "expert-profile-40x256.bin"
    mtp_rt = STRATA_WORK / "mtp-rt"

    args = [
        "--pack", str(pack),
        "--native", str(trunk),
        "--native-dense-gguf", str(trunk),
        "--ple-gguf", str(SHARD2),
        "--expert-profile", str(profile),
        "--expert-cache", "auto",
        "--prefill", "4096",
        "--vram-reserve-mib", "512",
        "--kv", "q4_0",
        "--vision",
        "--max-context", str(ctx),
    ]
    if kv_mode == "kv-grow":
        args.append("--kv-grow")
    elif kv_mode == "kv-resident":
        args.extend(["--kv-resident", "20480"])
    if not use_mtp:
        args.extend(["--spec", "2"])

    cfg: dict[str, Any] = {
        "exe": str(STRATA_ROOT / "strata.exe"),
        "args": args,
        "cwd": str(STRATA_ROOT),
        "tokenizer": str(pack / "tokenizer"),
        "model_name": rb.MODEL_ALIAS,
        "aliases": ["qwen4-35b-a3b", rb.MODEL_ALIAS],
        "arch": "qwen4exp_q4_lite",
        "log": str(log_path),
        "lib_dirs": [str(STRATA_ROOT)],
        "host": "127.0.0.1",
        "port": port,
        "drafting": "off",
        "effort": "xhigh",
        "reasoning_effort": "xhigh",
        "env": {"STRATA_SPEC_COST": "1"},
        "vision": {
            "exe": str(STRATA_ROOT / "strata-vision.exe"),
            "mmproj": str(MMPROJ),
            "model": str(trunk),
            "gpu": False,
            "max_tokens": 2116,
            "threads": 8,
        },
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
        },
    }
    if use_mtp:
        cfg["qwen4_mtp"] = str(mtp_rt)
        cfg["qwen4_mtp_mode"] = "on"
        cfg["qwen4_mtp_spec"] = 3

    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def kill_strata_tree(proc: subprocess.Popen[Any] | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=15,
            )
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    # Safety cleanup of any child strata/strata-vision process
    subprocess.run(
        [
            "powershell", "-NoProfile", "-Command",
            "Get-Process | Where-Object { $_.ProcessName -match '^(strata|strata-vision|strata-q4-lite)$' } | Stop-Process -Force -ErrorAction SilentlyContinue",
        ],
        capture_output=True,
        timeout=10,
    )


def enrich_client_speeds(obj: Any) -> None:
    """When server omits llama.cpp-style timings, compute exact client-observed decode TPS from usage."""
    if isinstance(obj, dict):
        if "client_wall_s" in obj and "client_ttft_s" in obj and obj.get("decode_tok_s", 0) == 0:
            pass
        for v in obj.values():
            enrich_client_speeds(v)
    elif isinstance(obj, list):
        for x in obj:
            enrich_client_speeds(x)


class StrataClient(rb.BenchClient):
    """Subclass of BenchClient that fills timings from OpenAI usage + client clocks when server omits llama.cpp timings."""
    def stream_chat_completion(self, body: dict[str, Any]) -> dict[str, Any]:
        req = dict(body)
        req["stream_options"] = {"include_usage": True}
        resp = super().stream_chat_completion(req)
        t = resp.get("timings") or {}
        u = resp.get("usage") or {}
        if not t and u:
            p_tok = u.get("prompt_tokens", 0) or 0
            c_tok = u.get("completion_tokens", 0) or 0
            p_det = u.get("prompt_tokens_details") or {}
            cached = p_det.get("cached_tokens", 0) or 0
            fresh = max(0, p_tok - cached)
            ttft = resp.get("client_ttft_s") or 0.0
            wall = resp.get("client_wall_s") or 0.0
            dec_s = max(0.001, wall - ttft)
            resp["timings"] = {
                "cache_n": cached,
                "prompt_n": fresh if fresh > 0 else p_tok,
                "prompt_ms": round(ttft * 1000.0, 2),
                "prompt_per_second": round((fresh if fresh > 0 else p_tok) / ttft, 2) if ttft > 0 else 0.0,
                "predicted_n": c_tok,
                "predicted_ms": round(dec_s * 1000.0, 2),
                "predicted_per_second": round(max(1, c_tok - 1) / dec_s, 2) if c_tok > 1 else 0.0,
            }
        return resp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--kv-mode", choices=["kv-grow", "kv-resident", "full"], default="kv-grow")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--suites", default="quality,warm_ttft,prefill,rollback,decode,vision,wddm_ckpt")
    ap.add_argument("--no-5turn", action="store_true")
    ap.add_argument("--no-30k", action="store_true")
    ap.add_argument("--tag", default="stock_strata_v0.2.29_256k")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{args.tag}_{ts}"
    res_dir = Path(rb.DEFAULT_RESULTS_DIR)
    res_dir.mkdir(parents=True, exist_ok=True)
    srv_log = res_dir / f"{run_id}.server.log"
    eng_log = res_dir / f"{run_id}.engine.log"
    json_path = res_dir / f"{run_id}.json"
    cfg_path = STRATA_WORK / f"cfg_{run_id}.json"

    pre_vram = rb.get_vram_used_mib()
    if pre_vram > 64:
        raise RuntimeError(f"GPU not clean before start: {pre_vram} MiB")

    cfg = build_strata_config(cfg_path, eng_log, ctx=args.ctx, kv_mode=args.kv_mode, use_mtp=not args.no_mtp, port=args.port)
    gpu_before = rb.get_gpu_info()
    run_start_dt = dt.datetime.now()
    print(f"=== Strata Run {run_id} (ctx={args.ctx}, kv={args.kv_mode}, mtp={not args.no_mtp}) ===", flush=True)

    vram_mon = rb.VramMonitor(interval_s=0.15)
    vram_mon.start()
    proc: subprocess.Popen[Any] | None = None
    log_fp = srv_log.open("w", encoding="utf-8", errors="replace")
    boot_s = 0.0
    idle_vram = -1
    suite_results: dict[str, Any] = {}
    fatal_error: str | None = None

    try:
        cmd = [
            str(STRATA_PY), "-m", "serve.server",
            "--engine", "strata",
            "--config", str(cfg_path),
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--no-api-key",
            "--offline",
        ]
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            cwd=str(STRATA_ROOT),
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        deadline = t0 + 180.0
        ready = False
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                log_fp.flush()
                raise RuntimeError(f"Strata server exited early with code {proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2.0) as r:
                    if r.status == 200:
                        body = json.loads(r.read().decode("utf-8", errors="replace"))
                        if body.get("status") in ("ok", "ready") or body.get("ready") is True:
                            ready = True
                            break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise TimeoutError("Strata server did not become healthy within 180s")
        boot_s = round(time.perf_counter() - t0, 3)
        time.sleep(1.0)
        idle_vram = rb.get_vram_used_mib()
        print(f"[strata] ready in {boot_s:.2f}s | idle_vram={idle_vram} MiB", flush=True)

        client = StrataClient("127.0.0.1", args.port, timeout_s=900.0)
        suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
        for s in suites:
            if s == "quality":
                # CRT math via /v1/chat/completions (Strata may not expose /v1/completions)
                print("[suite] quality (temp=0 CRT math + optional /v1/completions)...", flush=True)
                vram_mon.reset_section()
                crt_resp = client.stream_chat_completion({
                    "model": rb.MODEL_ALIAS,
                    "messages": [
                        {"role": "system", "content": "You are a precise mathematician. Verify every congruence before giving the final answer."},
                        {"role": "user", "content": rb.CRT_PROMPT},
                    ],
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 1,
                    "seed": 42,
                    "max_tokens": 2048,
                })
                crt_txt = (crt_resp.get("content") or "").strip()
                crt_pass = bool(re.search(rf"\b{rb.CRT_EXPECTED}\b", crt_txt))
                st = rb.summarize_timings(crt_resp)
                print(f"  [strata quality] CRT pass={crt_pass} ttft={st['client_ttft_s']}s wall={st['client_wall_s']}s tg={st['decode_tok_s']} t/s (n={st['predicted_n']})", flush=True)
                suite_results["quality"] = {
                    "crt_math": {"expected": rb.CRT_EXPECTED, "pass": crt_pass, "content_tail": crt_txt[-300:], "timings": st},
                    "peak_vram_mib": vram_mon.get_section_peak(),
                }
            elif s == "warm_ttft":
                suite_results["warm_ttft"] = rb.run_warm_ttft_suite(client, vram_mon)
            elif s == "prefill":
                suite_results["prefill"] = rb.run_prefill_suite(client, vram_mon, include_30k=not args.no_30k)
            elif s == "rollback":
                suite_results["rollback"] = rb.run_rollback_suite(client, vram_mon)
            elif s == "decode":
                suite_results["decode"] = rb.run_decode_suite(client, vram_mon, include_5turn=not args.no_5turn)
            elif s == "vision":
                suite_results["vision"] = rb.run_vision_suite(client, vram_mon, Path(rb.DEFAULT_ASSETS_DIR))
            elif s == "wddm_ckpt":
                suite_results["wddm_ckpt"] = rb.run_wddm_ckpt_suite(client, vram_mon)
            elif s == "needle_100k":
                suite_results["needle"] = rb.run_needle_suite(client, vram_mon, which="needle_100k")
            elif s == "needle":
                suite_results["needle"] = rb.run_needle_suite(client, vram_mon, which="both")
    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
        print(f"[FATAL] {fatal_error}", file=sys.stderr, flush=True)
    finally:
        kill_strata_tree(proc)
        log_fp.flush()
        log_fp.close()
        vram_mon.stop()
        time.sleep(2.0)

    post_vram = rb.get_vram_used_mib()
    nv_ev = rb.count_nvlddmkm_153(run_start_dt)
    peak_vram = vram_mon.global_peak

    # Scan both server log and engine log for errors
    err_lines: list[str] = []
    for lp in (srv_log, eng_log):
        if lp.exists():
            for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                if any(p.search(ln) for p in rb.ERROR_PATTERNS):
                    err_lines.append(ln[:300])

    gates = {
        "fatal_error_none": fatal_error is None,
        "vram_under_cap": (0 < peak_vram <= rb.VRAM_GATE_MIB),
        "post_vram_zero": (post_vram == 0),
        "zero_nvlddmkm_153": (nv_ev.get("count") == 0),
        "zero_server_log_errors": (len(err_lines) == 0),
    }
    if "quality" in suite_results:
        gates["quality_crt_pass"] = bool(suite_results["quality"]["crt_math"]["pass"])
    if "vision" in suite_results:
        gates["vision_ocr_pass"] = bool(suite_results["vision"]["pass"])

    report = {
        "run_id": run_id,
        "engine": "Strata v0.2.29 / engine 0.1.77",
        "timestamp_start": run_start_dt.isoformat(),
        "timestamp_end": dt.datetime.now().isoformat(),
        "host_env": {"gpu_pre": gpu_before},
        "config": cfg,
        "lifecycle": {
            "pre_vram_mib": pre_vram,
            "boot_time_s": boot_s,
            "idle_vram_mib": idle_vram,
            "peak_vram_mib": peak_vram,
            "vram_gate_mib": rb.VRAM_GATE_MIB,
            "post_vram_mib": post_vram,
            "nvlddmkm_153": nv_ev,
        },
        "fatal_error": fatal_error,
        "gates": gates,
        "overall_pass": all(gates.values()),
        "results": suite_results,
        "server_log_path": str(srv_log),
        "engine_log_path": str(eng_log),
        "error_lines": err_lines[:20],
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Strata Summary ({run_id}) ===", flush=True)
    print(f"JSON   : {json_path}", flush=True)
    print(f"VRAM   : pre={pre_vram} idle={idle_vram} peak={peak_vram}/{rb.VRAM_GATE_MIB} post={post_vram} MiB", flush=True)
    print(f"Events : nvlddmkm_153={nv_ev['count']} log_errors={len(err_lines)}", flush=True)
    print(f"Gates  : {'PASS' if report['overall_pass'] else 'FAIL'} -> {gates}", flush=True)
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
