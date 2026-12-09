#!/usr/bin/env python3
r"""
Track A: Controlled End-to-End Pelican SVG Replay via real `dsh --profile headless`.

Clears the target workspace directory, boots the actual production D:\llm\qwen4\start-gsq-256k.bat,
executes the exact prompt "创建一个HTML，内容是SVG 绘制一个鹈鹕骑自行车的2D动画", collects
server-side per-turn telemetry + dsh event telemetry + VRAM + nvlddmkm 153 + HTML validation,
and shuts down cleanly to 0 MiB VRAM.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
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

WORKSPACE = Path.home() / "Desktop" / "default"
BAT_PATH = Path(r"D:\llm\qwen4\start-gsq-256k.bat")
DSH_DESKTOP_PATCH = Path.home() / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml"
DSH_LOCAL_PATCH = BENCH_DIR / "dsh_local_qwen4.patch.yml"
PROMPT = "创建一个HTML，内容是SVG 绘制一个鹈鹕骑自行车的2D动画"


def clear_workspace(ws: Path) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    for item in ws.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def parse_llama_server_turns(log_path: Path) -> dict[str, Any]:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    lines = txt.splitlines()
    turns: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    checkpoints_created = 0
    checkpoints_restored = 0
    errors: list[str] = []

    re_launch = re.compile(r"launch_slot_: id\s+\d+ \| task (\d+)")
    re_restore = re.compile(r"restored context checkpoint.*n_tokens = (\d+)")
    re_pp = re.compile(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens\s+\([^,]+,\s+([\d.]+) tokens per second")
    re_tg = re.compile(r"^\S+.*?\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens\s+\([^,]+,\s+([\d.]+) tokens per second")
    re_acc = re.compile(r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)")
    re_rel = re.compile(r"stop processing: n_tokens = (\d+), truncated = (\d+)")

    for ln in lines:
        for pat in rb.ERROR_PATTERNS:
            if pat.search(ln):
                errors.append(ln[:300])
                break
        if "created context checkpoint" in ln:
            checkpoints_created += 1
        if "restored context checkpoint" in ln:
            checkpoints_restored += 1

        m = re_launch.search(ln)
        if m:
            cur = {"task": int(m.group(1)), "cache_n": 0, "prompt_n": 0, "prompt_ms": 0.0, "prompt_tok_s": 0.0,
                   "eval_n": 0, "eval_ms": 0.0, "eval_tok_s": 0.0, "draft_acc": None, "end_n_tokens": 0}
            continue
        m = re_restore.search(ln)
        if m and cur:
            cur["cache_n"] = int(m.group(1))
        m = re_pp.search(ln)
        if m and cur:
            cur["prompt_ms"] = float(m.group(1))
            cur["prompt_n"] = int(m.group(2))
            cur["prompt_tok_s"] = float(m.group(3))
        elif "prompt eval time =" not in ln:
            m = re_tg.search(ln)
            if m and cur:
                cur["eval_ms"] = float(m.group(1))
                cur["eval_n"] = int(m.group(2))
                cur["eval_tok_s"] = float(m.group(3))
        m = re_acc.search(ln)
        if m and cur:
            cur["draft_acc"] = round(float(m.group(1)) * 100.0, 2)
            cur["draft_accepted"] = int(m.group(2))
            cur["draft_generated"] = int(m.group(3))
            cur["draft_mean_len"] = float(m.group(4))
        m = re_rel.search(ln)
        if m and cur:
            cur["end_n_tokens"] = int(m.group(1))
            cur["truncated"] = int(m.group(2))
            # If cache_n wasn't set by checkpoint restore, infer from end_n_tokens - prompt_n - eval_n
            if cur["cache_n"] == 0 and cur["end_n_tokens"] > cur["prompt_n"] + cur["eval_n"] + 5:
                cur["cache_n"] = max(0, cur["end_n_tokens"] - cur["prompt_n"] - cur["eval_n"])
            turns.append(cur)
            cur = {}

    tot_pp_n = sum(t["prompt_n"] for t in turns)
    tot_cache_n = sum(t["cache_n"] for t in turns)
    tot_pp_ms = sum(t["prompt_ms"] for t in turns)
    tot_ev_n = sum(t["eval_n"] for t in turns)
    tot_ev_ms = sum(t["eval_ms"] for t in turns)
    pp_s_list = [t["prompt_ms"] / 1000.0 for t in turns if t["prompt_n"] > 0]
    peak_ctx = max((t["end_n_tokens"] for t in turns), default=0)

    return {
        "n_llm_turns": len(turns),
        "turns": turns,
        "total_prompt_new_tokens": tot_pp_n,
        "total_prompt_cached_tokens": tot_cache_n,
        "kv_cache_hit_pct": round(100.0 * tot_cache_n / max(1, tot_cache_n + tot_pp_n), 2),
        "total_prompt_eval_s": round(tot_pp_ms / 1000.0, 2),
        "avg_ttft_s": round(statistics.mean(pp_s_list), 3) if pp_s_list else None,
        "median_ttft_s": round(statistics.median(pp_s_list), 3) if pp_s_list else None,
        "total_eval_tokens": tot_ev_n,
        "total_eval_s": round(tot_ev_ms / 1000.0, 2),
        "weighted_decode_tok_s": round(1000.0 * tot_ev_n / tot_ev_ms, 2) if tot_ev_ms > 0 else 0.0,
        "peak_ctx_tokens": peak_ctx,
        "peak_ctx_pct_of_256k": round(100.0 * peak_ctx / 262144.0, 2),
        "checkpoints_created": checkpoints_created,
        "checkpoints_restored": checkpoints_restored,
        "error_count": len(errors),
        "errors": errors[:20],
    }


def inspect_workspace_html(ws: Path) -> list[dict[str, Any]]:
    out = []
    for p in sorted(ws.rglob("*.html")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        low = txt.lower()
        out.append({
            "path": str(p),
            "size_bytes": p.stat().st_size,
            "has_html_tag": ("<html" in low and "</html>" in low),
            "has_svg_tag": ("<svg" in low and "</svg>" in low),
            "svg_elements": len(re.findall(r"<(path|circle|ellipse|rect|line|polygon|polyline|g)\b", low)),
            "has_animation": any(k in low for k in ("@keyframes", "<animate", "requestanimationframe", "animatetransform")),
        })
    return out


def main() -> int:
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = sys.argv[1] if len(sys.argv) > 1 else "r3_final"
    run_id = f"e2e_pelican_{tag}_{ts}"
    res_dir = Path(rb.DEFAULT_RESULTS_DIR)
    res_dir.mkdir(parents=True, exist_ok=True)
    srv_log = res_dir / f"{run_id}.server.log"
    ndjson_log = res_dir / f"{run_id}.dsh.ndjson"
    stderr_log = res_dir / f"{run_id}.dsh.stderr.log"
    json_path = res_dir / f"{run_id}.json"

    stray = rb.list_stray_servers()
    if stray:
        raise RuntimeError(f"Stray servers before Track A: {stray}")
    pre_vram = rb.get_vram_used_mib()
    if pre_vram > 64:
        raise RuntimeError(f"GPU not clean before Track A: {pre_vram} MiB")

    clear_workspace(WORKSPACE)
    print(f"=== Track A: {run_id} ===", flush=True)
    print(f"Workspace cleared: {WORKSPACE}", flush=True)

    run_start_dt = dt.datetime.now()
    vram_mon = rb.VramMonitor(interval_s=0.15)
    vram_mon.start()

    srv_fp = srv_log.open("w", encoding="utf-8", errors="replace")
    srv_proc: subprocess.Popen[Any] | None = None
    boot_s = 0.0
    idle_vram = -1
    dsh_rc = -1
    dsh_wall_s = 0.0
    fatal_error: str | None = None

    try:
        t0 = time.perf_counter()
        srv_proc = subprocess.Popen(
            ["cmd.exe", "/c", str(BAT_PATH)],
            stdin=subprocess.PIPE,
            stdout=srv_fp,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        ready = False
        while time.perf_counter() - t0 < 90.0:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2.0) as r:
                    if r.status == 200 and json.loads(r.read())["status"] == "ok":
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.25)
        if not ready:
            raise TimeoutError("Production start-gsq-256k.bat failed to become healthy in 90s")
        boot_s = round(time.perf_counter() - t0, 2)
        time.sleep(0.5)
        idle_vram = rb.get_vram_used_mib()
        print(f"[server] production start-gsq-256k.bat ready in {boot_s}s | idle_vram={idle_vram} MiB", flush=True)

        dsh_cmd = [
            "powershell", "-NoProfile", "-Command",
            f"dsh --profile headless --patch '{DSH_DESKTOP_PATCH}' --patch '{DSH_LOCAL_PATCH}' "
            f"--permission-mode workspace-write --approval-policy never --json '{PROMPT}'"
        ]
        print("[dsh] starting headless pelican SVG task...", flush=True)
        t_dsh = time.perf_counter()
        with ndjson_log.open("w", encoding="utf-8", errors="replace") as out_f, \
             stderr_log.open("w", encoding="utf-8", errors="replace") as err_f:
            dsh_proc = subprocess.Popen(
                dsh_cmd,
                cwd=str(WORKSPACE),
                stdout=out_f,
                stderr=err_f,
            )
            dsh_rc = dsh_proc.wait(timeout=1800)
        dsh_wall_s = round(time.perf_counter() - t_dsh, 2)
        print(f"[dsh] finished rc={dsh_rc} wall={dsh_wall_s}s ({dsh_wall_s/60.0:.2f} min)", flush=True)
    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
        print(f"[FATAL] {fatal_error}", file=sys.stderr, flush=True)
    finally:
        if srv_proc is not None and srv_proc.poll() is None:
            try:
                srv_proc.send_signal(signal.CTRL_BREAK_EVENT)
                srv_proc.wait(timeout=12.0)
            except Exception:
                subprocess.run(["taskkill", "/PID", str(srv_proc.pid), "/T", "/F"], capture_output=True)
        subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
            capture_output=True,
        )
        srv_fp.flush()
        srv_fp.close()
        vram_mon.stop()
        time.sleep(2.0)

    post_vram = rb.get_vram_used_mib()
    nv_ev = rb.count_nvlddmkm_153(run_start_dt)
    srv_stats = parse_llama_server_turns(srv_log)
    html_files = inspect_workspace_html(WORKSPACE)

    # Parse dsh event summary (event types & step count, no secrets)
    dsh_events_count = 0
    dsh_event_types: dict[str, int] = {}
    if ndjson_log.exists():
        for ln in ndjson_log.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                ev = json.loads(ln)
                dsh_events_count += 1
                et = str(ev.get("type", "unknown"))
                dsh_event_types[et] = dsh_event_types.get(et, 0) + 1
            except Exception:
                pass

    valid_html = any(h["has_html_tag"] and h["has_svg_tag"] and h["has_animation"] for h in html_files)
    gates = {
        "fatal_error_none": fatal_error is None,
        "dsh_exit_zero": (dsh_rc == 0),
        "valid_animated_svg_html": valid_html,
        "vram_under_cap": (0 < vram_mon.global_peak <= rb.VRAM_GATE_MIB),
        "post_vram_zero": (post_vram == 0),
        "zero_nvlddmkm_153": (nv_ev.get("count") == 0),
        "zero_server_log_errors": (srv_stats["error_count"] == 0),
    }

    report = {
        "run_id": run_id,
        "track": "Track A - Controlled Pelican SVG End-to-End Replay",
        "client": "dsh --profile headless (local-qwen4 / Qwen4-35B-A3B-256K, xhigh)",
        "launcher": str(BAT_PATH),
        "workspace": str(WORKSPACE),
        "prompt": PROMPT,
        "timestamp_start": run_start_dt.isoformat(),
        "timestamp_end": dt.datetime.now().isoformat(),
        "lifecycle": {
            "pre_vram_mib": pre_vram,
            "boot_time_s": boot_s,
            "idle_vram_mib": idle_vram,
            "peak_vram_mib": vram_mon.global_peak,
            "vram_gate_mib": rb.VRAM_GATE_MIB,
            "post_vram_mib": post_vram,
            "nvlddmkm_153": nv_ev,
        },
        "dsh_summary": {
            "exit_code": dsh_rc,
            "total_wall_s": dsh_wall_s,
            "total_wall_min": round(dsh_wall_s / 60.0, 2),
            "events_count": dsh_events_count,
            "event_types": dsh_event_types,
        },
        "server_telemetry": srv_stats,
        "generated_html_files": html_files,
        "fatal_error": fatal_error,
        "gates": gates,
        "overall_pass": all(gates.values()),
        "server_log_path": str(srv_log),
        "dsh_ndjson_path": str(ndjson_log),
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Track A Summary ({run_id}) ===", flush=True)
    print(f"JSON   : {json_path}", flush=True)
    print(f"Wall   : {dsh_wall_s}s ({dsh_wall_s/60.0:.2f} min) | turns={srv_stats['n_llm_turns']} | "
          f"avg_ttft={srv_stats['avg_ttft_s']}s | med_ttft={srv_stats['median_ttft_s']}s | "
          f"wtd_decode={srv_stats['weighted_decode_tok_s']} t/s | cache_hit={srv_stats['kv_cache_hit_pct']}% | "
          f"peak_ctx={srv_stats['peak_ctx_tokens']} ({srv_stats['peak_ctx_pct_of_256k']}%)", flush=True)
    print(f"HTML   : {html_files}", flush=True)
    print(f"VRAM   : pre={pre_vram} idle={idle_vram} peak={vram_mon.global_peak}/{rb.VRAM_GATE_MIB} post={post_vram} MiB | nvlddmkm_153={nv_ev['count']}", flush=True)
    print(f"Gates  : {'PASS' if report['overall_pass'] else 'FAIL'} -> {gates}", flush=True)
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
