#!/usr/bin/env python3
"""
Reproducible Benchmark & Profiling Harness for Qwen4-35B-A3B (8 GB VRAM / 16 GB RAM Windows).

Covers:
  - quality   : temp=0 CRT math + deterministic code generation with top-1/top-5 logprob parity
  - warm_ttft : incremental warm-turn TTFT across delta=[16,32,64,128,256,512,1024,2048] on 8K ctx
  - prefill   : cold 10K and 30K prefill TTFT & throughput
  - rollback  : tool-call JSON parameter reorder rollback TTFT & cache retention
  - decode    : 12K realistic coding (temp=1.0 xhigh + temp=0) & 5-turn agentic session (10K->50K)
  - needle    : 100K and 200K needle-in-a-haystack (-c 262144)
  - vision    : Anthropic /v1/messages SSE OCR (CPU mmproj, 0 extra VRAM check)
  - wddm_ckpt : rapid checkpoint rotation/eviction stress + Windows Event Log nvlddmkm 153 == 0
  - profile   : deep instrumentation run (LLAMA_MOE_CACHE_PROFILE=1, LLAMA_STEP_PROFILE=10)

Hardware hygiene gates enforced automatically:
  - 0 stray llama-server / strata processes before and after run
  - Peak VRAM <= 7,650 MiB (RTX 4060 Laptop 8 GB, 7,956 MiB usable)
  - 0 MiB VRAM after clean server exit
  - 0 Windows System Event Log nvlddmkm Event ID 153 during run window
  - 0 CUDA / assert / OOM errors in server log
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import http.client
import io
import json
import math
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Default paths (all heavy artifacts strictly on D:\llm)
# ---------------------------------------------------------------------------
DEFAULT_MODEL = r"D:\llm\qwen4\models\GSQ-RCO\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
DEFAULT_DRAFT = r"D:\llm\qwen4\models\GSQ-RCO\dflash2-Qwen4-35B-A3B-MXFP4.gguf"
DEFAULT_MMPROJ = r"D:\llm\qwen4\models\GSQ-RCO\mmproj-Qwen4-35B-A3B-BF16.gguf"
DEFAULT_PROD_BIN = r"D:\llm\qwen4\bin-zen4\llama-server.exe"
DEFAULT_EXP_BIN = r"D:\llm\qwen4\bin-zen4-exp\llama-server.exe"
BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = str(BENCH_DIR / "results")
DEFAULT_ASSETS_DIR = str(BENCH_DIR / "assets")

VRAM_GATE_MIB = 7650
MODEL_ALIAS = "Qwen4-35B-A3B-256K"

# Exact Round-1 production env from D:\llm\qwen4\start-gsq-256k.bat
PROD_ENV: dict[str, str] = {
    "GGML_CUDA_WDDM_FLUSH": "1",
    "LLAMA_DFLASH2_TOP_P": "0.0",
    "LLAMA_DECODE_CKPT": "1",
    "LLAMA_LAYERWISE_PREFILL": "1",
    "LLAMA_LAYERWISE_SLOTS": "2",
    "LLAMA_LAYERWISE_BORROW_CACHE": "1",
    "LLAMA_LAYERWISE_ASYNC_UPLOAD": "1",
    "LLAMA_MOE_CACHE_DIRECT_IO": "2",
    "LLAMA_MOE_CACHE_PREFILL_WARM": "1",
    "LLAMA_MOE_CACHE_PREFILL_STAGE_MIB": "32",
    "LLAMA_MOE_CACHE_PREFILL_THREADS": "6",
    "LLAMA_SCHED_DEFER_HOST_SYNC": "1",
    "LLAMA_MOE_CACHE_PIN_MAX_MIB": "5200",
    "LLAMA_MOE_CACHE_PIN_MARGIN_MIB": "2048",
    "LLAMA_MOE_CACHE_ADMIT_RATIO": "1.2",
    "LLAMA_MOE_CACHE_UNPIN_BOOST": "2.0",
    "LLAMA_MOE_CACHE_UNPIN_ADMIT": "2.0",
    "LLAMA_MOE_CACHE_UNPIN_CPU_SHARE": "0.05",
    "LLAMA_MOE_CACHE_PREFETCH": "0",
    "LLAMA_MOE_CACHE_STAGE_MIB": "0",
    "LLAMA_MOE_CACHE_MIN_SLOTS": "64",
    "LLAMA_KPOOL_RESERVE_NEW": "256",
}


def build_prod_args(
    model: str,
    draft: str,
    mmproj: str,
    host: str,
    port: int,
    ctx_size: int = 262144,
) -> list[str]:
    return [
        "-m", model,
        "--mmproj", mmproj,
        "--no-mmproj-offload",
        "--alias", MODEL_ALIAS,
        "--host", host,
        "--port", str(port),
        "-np", "1",
        "-ngl", "99",
        "-ncmoe", "41",
        "--load-mode", "auto",
        "--lazy-mode", "on",
        "--cache-ram", "0",
        "--fit", "off",
        "--ctx-checkpoints", "6",
        "--moe-cache-mib", "3100",
        "--moe-cache-cpu-share", "0.5",
        "--backend-sampling",
        "-ot", "per_layer_token_embd=CPU,token_embd.weight=CPU",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-c", str(ctx_size),
        "-b", "8192",
        "-ub", "512",
        "-t", "8",
        "-tb", "8",
        "-C", "0x5555",
        "-Cb", "0x5555",
        "--cpu-strict", "1",
        "--cpu-strict-batch", "1",
        "--prio", "2",
        "--prio-batch", "2",
        "--poll", "100",
        "--poll-batch", "100",
        "-md", draft,
        "--spec-type", "draft-dflash2",
        "--spec-draft-sampling", "probabilistic",
        "--spec-draft-n-max", "4",
        "--spec-draft-p-min", "0.0",
        "--spec-draft-n-ubatch", "16",
        "--jinja",
        "--reasoning", "on",
        "--reasoning-format", "deepseek",
        "--temp", "1.0",
        "--top-p", "0.95",
        "--top-k", "20",
        "--min-p", "0.0",
        "--presence-penalty", "0.0",
        "--repeat-penalty", "1.0",
        "--no-warmup",
    ]


def build_stock_bare_args(
    model: str,
    mmproj: str,
    host: str,
    port: int,
    ctx_size: int = 262144,
) -> list[str]:
    # Clean stock official llama.cpp defaults without draft or custom tuning.
    return [
        "-m", model,
        "--mmproj", mmproj,
        "--no-mmproj-offload",
        "--alias", MODEL_ALIAS,
        "--host", host,
        "--port", str(port),
        "-np", "1",
        "-ngl", "99",
        "-ncmoe", "41",
        "--fit", "off",
        "-ot", "per_layer_token_embd=CPU,token_embd.weight=CPU",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-c", str(ctx_size),
        "--jinja",
        "--reasoning", "on",
        "--reasoning-format", "deepseek",
        "--temp", "1.0",
        "--top-p", "0.95",
        "--top-k", "20",
        "--min-p", "0.0",
        "--presence-penalty", "0.0",
        "--repeat-penalty", "1.0",
        "--no-warmup",
    ]


def build_stock_best_args(
    model: str,
    draft: str,
    mmproj: str,
    host: str,
    port: int,
    ctx_size: int = 262144,
    moe_cache_mib: int = 2160,
) -> list[str]:
    # Best unmodified official llama.cpp CLI flags + DFlash-2 MXFP4 (no custom code/env).
    return [
        "-m", model,
        "--mmproj", mmproj,
        "--no-mmproj-offload",
        "--alias", MODEL_ALIAS,
        "--host", host,
        "--port", str(port),
        "-np", "1",
        "-ngl", "99",
        "-ncmoe", "41",
        "--load-mode", "auto",
        "--lazy-mode", "on",
        "--cache-ram", "0",
        "--fit", "off",
        "--ctx-checkpoints", "6",
        "--moe-cache-mib", str(moe_cache_mib),
        "--moe-cache-cpu-share", "0.5",
        "--backend-sampling",
        "-ot", "per_layer_token_embd=CPU,token_embd.weight=CPU",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-c", str(ctx_size),
        "-b", "2048",
        "-ub", "256",
        "-t", "8",
        "-tb", "8",
        "-C", "0x5555",
        "-Cb", "0x5555",
        "--cpu-strict", "1",
        "--cpu-strict-batch", "1",
        "--prio", "2",
        "--prio-batch", "2",
        "--poll", "100",
        "--poll-batch", "100",
        "-md", draft,
        "--spec-type", "draft-dflash2",
        "--spec-draft-sampling", "probabilistic",
        "--spec-draft-n-max", "4",
        "--spec-draft-p-min", "0.0",
        "--spec-draft-n-ubatch", "16",
        "--jinja",
        "--reasoning", "on",
        "--reasoning-format", "deepseek",
        "--temp", "1.0",
        "--top-p", "0.95",
        "--top-k", "20",
        "--min-p", "0.0",
        "--presence-penalty", "0.0",
        "--repeat-penalty", "1.0",
        "--no-warmup",
    ]


def build_stock_mtp_args(
    model: str,
    mmproj: str,
    host: str,
    port: int,
    ctx_size: int = 262144,
    moe_cache_mib: int = 1800,
) -> list[str]:
    # Best unmodified official llama.cpp CLI flags + native built-in MTP speculative decoding.
    return [
        "-m", model,
        "--mmproj", mmproj,
        "--no-mmproj-offload",
        "--alias", MODEL_ALIAS,
        "--host", host,
        "--port", str(port),
        "-np", "1",
        "-ngl", "99",
        "-ncmoe", "41",
        "--load-mode", "auto",
        "--lazy-mode", "on",
        "--cache-ram", "0",
        "--fit", "off",
        "--ctx-checkpoints", "6",
        "--moe-cache-mib", str(moe_cache_mib),
        "--moe-cache-cpu-share", "0.5",
        "--backend-sampling",
        "-ot", "per_layer_token_embd=CPU,token_embd.weight=CPU",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-c", str(ctx_size),
        "-b", "2048",
        "-ub", "512",
        "-t", "8",
        "-tb", "8",
        "-C", "0x5555",
        "-Cb", "0x5555",
        "--cpu-strict", "1",
        "--cpu-strict-batch", "1",
        "--prio", "2",
        "--prio-batch", "2",
        "--poll", "100",
        "--poll-batch", "100",
        "--spec-type", "draft-mtp",
        "--spec-draft-sampling", "probabilistic",
        "--jinja",
        "--reasoning", "on",
        "--reasoning-format", "deepseek",
        "--temp", "1.0",
        "--top-p", "0.95",
        "--top-k", "20",
        "--min-p", "0.0",
        "--presence-penalty", "0.0",
        "--repeat-penalty", "1.0",
        "--no-warmup",
    ]


# ---------------------------------------------------------------------------
# System / GPU / Event Log Helpers
# ---------------------------------------------------------------------------
def get_gpu_info() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "memory_total_mib": int(parts[1]),
            "memory_used_mib": int(parts[2]),
            "memory_free_mib": int(parts[3]),
            "driver_version": parts[4],
        }
    except Exception as e:
        return {"error": str(e)}


def get_vram_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def list_stray_servers() -> list[dict[str, Any]]:
    ps = (
        "Get-Process | Where-Object { $_.ProcessName -match '^(llama-server|llama-cli|strata|strata-server)$' } "
        "| Select-Object ProcessName,Id | ConvertTo-Json -Compress"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            timeout=10,
        ).strip()
        if not out:
            return []
        parsed = json.loads(out)
        if isinstance(parsed, dict):
            return [parsed]
        return parsed
    except Exception:
        return []


def count_nvlddmkm_153(since_dt: dt.datetime) -> dict[str, Any]:
    # Query Windows System Event Log for nvlddmkm Event ID 153 strictly after since_dt
    iso_local = since_dt.strftime("%Y-%m-%dT%H:%M:%S")
    ps = (
        f"$t = [datetime]::Parse('{iso_local}'); "
        "$ev = Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'; Id=153; StartTime=$t} "
        "-ErrorAction SilentlyContinue; "
        "if ($ev) { @($ev | ForEach-Object { $_.TimeCreated.ToString('o') }) | ConvertTo-Json -Compress } "
        "else { '[]' }"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            timeout=15,
        ).strip()
        parsed = json.loads(out) if out else []
        if isinstance(parsed, str):
            parsed = [parsed]
        return {"count": len(parsed), "timestamps": parsed}
    except Exception as e:
        return {"count": -1, "error": str(e), "timestamps": []}


def sha256_file_head_tail(path: str) -> str:
    """Fast deterministic fingerprint for large binaries (full hash if <= 256 MB)."""
    p = Path(path)
    if not p.exists():
        return "MISSING"
    sz = p.stat().st_size
    h = hashlib.sha256()
    with p.open("rb") as f:
        if sz <= 256 * 1024 * 1024:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
            return h.hexdigest()
        # For multi-GB GGUF files, hash size + first 4 MiB + last 4 MiB
        h.update(str(sz).encode())
        h.update(f.read(4 * 1024 * 1024))
        f.seek(max(0, sz - 4 * 1024 * 1024))
        h.update(f.read(4 * 1024 * 1024))
        return "quick:" + h.hexdigest()


class VramMonitor:
    def __init__(self, interval_s: float = 0.2):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.global_peak = 0
        self.section_peak = 0
        self.last_mib = 0
        self.samples = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def reset_section(self) -> int:
        cur = get_vram_used_mib()
        with self._lock:
            self.section_peak = max(0, cur)
            self.last_mib = max(0, cur)
            if cur > self.global_peak:
                self.global_peak = cur
        return cur

    def get_section_peak(self) -> int:
        with self._lock:
            return self.section_peak

    def _run(self) -> None:
        while not self._stop.is_set():
            v = get_vram_used_mib()
            if v >= 0:
                with self._lock:
                    self.last_mib = v
                    self.samples += 1
                    if v > self.global_peak:
                        self.global_peak = v
                    if v > self.section_peak:
                        self.section_peak = v
            self._stop.wait(self.interval_s)


# ---------------------------------------------------------------------------
# Server Lifecycle Manager
# ---------------------------------------------------------------------------
class ServerManager:
    def __init__(
        self,
        binary: str,
        args: list[str],
        env_overrides: dict[str, str],
        log_path: Path,
        host: str = "127.0.0.1",
        port: int = 8080,
        startup_timeout_s: float = 180.0,
    ):
        self.binary = binary
        self.args = args
        self.env_overrides = env_overrides
        self.log_path = log_path
        self.host = host
        self.port = port
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen[Any] | None = None
        self.log_fp: Any = None
        self.boot_time_s: float = 0.0
        self.idle_vram_mib: int = -1
        self.pre_vram_mib: int = -1
        self.post_vram_mib: int = -1

    def start(self) -> None:
        stray = list_stray_servers()
        if stray:
            raise RuntimeError(f"Stray server processes detected before start: {stray}")
        self.pre_vram_mib = get_vram_used_mib()
        if self.pre_vram_mib > 64:
            raise RuntimeError(
                f"GPU not clean before start: {self.pre_vram_mib} MiB in use (expected 0 MiB)"
            )

        env = os.environ.copy()
        # Prevent stale user env vars from polluting clean stock/ablation runs
        for k in list(env.keys()):
            if k.startswith(("LLAMA_", "GGML_")):
                del env[k]
        env.update(self.env_overrides)

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fp = self.log_path.open("w", encoding="utf-8", errors="replace")

        cmd = [self.binary] + self.args
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdout=self.log_fp,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(Path(self.binary).parent),
            creationflags=creationflags,
        )

        url = f"http://{self.host}:{self.port}/health"
        deadline = t0 + self.startup_timeout_s
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                self.log_fp.flush()
                tail = self._read_log_tail(40)
                raise RuntimeError(
                    f"Server exited early with code {self.proc.returncode}.\nLog tail:\n{tail}"
                )
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8", errors="replace"))
                        if body.get("status") == "ok":
                            self.boot_time_s = round(time.perf_counter() - t0, 3)
                            time.sleep(0.5)
                            self.idle_vram_mib = get_vram_used_mib()
                            return
            except Exception:
                pass
            time.sleep(0.25)

        self.stop()
        raise TimeoutError(f"Server did not become healthy within {self.startup_timeout_s}s")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                if os.name == "nt":
                    self.proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    self.proc.terminate()
                self.proc.wait(timeout=15.0)
            except Exception:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=5.0)
                except Exception:
                    self.proc.kill()
                    self.proc.wait(timeout=5.0)
        if self.log_fp is not None:
            try:
                self.log_fp.flush()
                self.log_fp.close()
            except Exception:
                pass
            self.log_fp = None
        time.sleep(1.5)
        self.post_vram_mib = get_vram_used_mib()

    def _read_log_tail(self, lines: int = 40) -> str:
        try:
            txt = self.log_path.read_text(encoding="utf-8", errors="replace")
            return "\n".join(txt.splitlines()[-lines:])
        except Exception:
            return ""


# ---------------------------------------------------------------------------
# HTTP / SSE Client Helpers
# ---------------------------------------------------------------------------
class BenchClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8080, timeout_s: float = 900.0):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self.base_url = f"http://{host}:{port}"

    def tokenize(self, text: str) -> int:
        payload = json.dumps({"content": text, "add_special": False}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/tokenize",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return len(data.get("tokens", []))
        except Exception:
            # Fallback heuristic if /tokenize is absent
            return max(1, int(len(text) / 3.8))

    def post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        payload = json.dumps(body).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        t0 = time.perf_counter()
        try:
            conn.request("POST", path, body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            wall_s = time.perf_counter() - t0
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} on {path}: {raw[:500]}")
            data = json.loads(raw)
            data["_client_wall_s"] = round(wall_s, 4)
            return data
        finally:
            conn.close()

    def stream_chat_completion(self, body: dict[str, Any]) -> dict[str, Any]:
        req_body = dict(body)
        req_body["stream"] = True
        payload = json.dumps(req_body).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        t0 = time.perf_counter()
        ttft_s: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        timings: dict[str, Any] = {}
        usage: dict[str, Any] = {}
        finish_reason: str | None = None
        chunks = 0

        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_txt = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {resp.status} on /v1/chat/completions: {err_txt[:500]}")

            while True:
                line_b = resp.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                chunks += 1
                if "timings" in ev and isinstance(ev["timings"], dict):
                    timings = ev["timings"]
                if "usage" in ev and isinstance(ev["usage"], dict):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    rc = delta.get("reasoning_content")
                    cc = delta.get("content")
                    if (rc or cc) and ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    if rc:
                        reasoning_parts.append(rc)
                    if cc:
                        content_parts.append(cc)
            wall_s = time.perf_counter() - t0
        finally:
            conn.close()

        return {
            "client_ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
            "client_wall_s": round(wall_s, 4),
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "finish_reason": finish_reason,
            "chunks": chunks,
            "timings": timings,
            "usage": usage,
        }

    def stream_anthropic_messages(self, body: dict[str, Any]) -> dict[str, Any]:
        req_body = dict(body)
        req_body["stream"] = True
        payload = json.dumps(req_body).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        t0 = time.perf_counter()
        ttft_s: float | None = None
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        event_count = 0
        timings: dict[str, Any] = {}
        try:
            conn.request(
                "POST",
                "/v1/messages",
                body=payload,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": "bench-local",
                    "anthropic-version": "2023-06-01",
                },
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_txt = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {resp.status} on /v1/messages: {err_txt[:500]}")

            while True:
                line_b = resp.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                event_count += 1
                if "timings" in ev and isinstance(ev["timings"], dict):
                    timings = ev["timings"]
                ev_type = ev.get("type", "")
                if ev_type == "content_block_delta":
                    delta = ev.get("delta") or {}
                    dtype = delta.get("type", "")
                    if dtype == "text_delta" and delta.get("text"):
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        text_parts.append(delta["text"])
                    elif dtype == "thinking_delta" and delta.get("thinking"):
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        thinking_parts.append(delta["thinking"])
            wall_s = time.perf_counter() - t0
        finally:
            conn.close()

        return {
            "client_ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
            "client_wall_s": round(wall_s, 4),
            "sse_events": event_count,
            "text": "".join(text_parts),
            "thinking": "".join(thinking_parts),
            "timings": timings,
        }


# ---------------------------------------------------------------------------
# Deterministic Corpus & Image Generators
# ---------------------------------------------------------------------------
def make_code_block(idx: int) -> str:
    return (
        f"# --- module_worker_{idx:04d}.py ---\n"
        f"class TaskScheduler_{idx:04d}:\n"
        f"    \"\"\"Deterministic worker queue shard {idx} for cacheable telemetry pipeline.\"\"\"\n"
        f"    def __init__(self, capacity: int = {64 + (idx % 128)}, stride: int = {1 + (idx % 7)}):\n"
        f"        self.capacity = capacity\n"
        f"        self.stride = stride\n"
        f"        self.ring = [0] * capacity\n"
        f"        self.cursor = 0\n"
        f"        self.checksum = {(idx * 2654435761) & 0xFFFF}\n\n"
        f"    def push_batch(self, items: list[int]) -> int:\n"
        f"        total = 0\n"
        f"        for val in items:\n"
        f"            slot = (self.cursor + self.stride) % self.capacity\n"
        f"            self.ring[slot] = (val ^ self.checksum) & 0xFFFFFFFF\n"
        f"            self.cursor = slot\n"
        f"            total += self.ring[slot]\n"
        f"        return total\n\n"
    )


def build_exact_token_text(
    client: BenchClient,
    target_tokens: int,
    seed_tag: str,
    start_idx: int = 0,
    needle: tuple[float, str] | None = None,
) -> tuple[str, int]:
    """Deterministically builds a realistic code corpus calibrated close to target_tokens."""
    # Measure average tokens per block once using a 4-block sample
    sample_blocks = "".join(make_code_block(start_idx + i) for i in range(4))
    toks_per_block = max(1.0, client.tokenize(sample_blocks) / 4.0)

    header = f"# Benchmark Corpus Tag: {seed_tag}\n"
    header_toks = client.tokenize(header)
    rem_toks = max(1, target_tokens - header_toks)
    n_blocks = max(1, int(rem_toks / toks_per_block))

    parts: list[str] = [header]
    needle_pos = int(n_blocks * needle[0]) if needle else -1
    for i in range(n_blocks):
        if i == needle_pos and needle is not None:
            parts.append(
                f"\n# [CRITICAL RECORD] The verified secret audit passkey is: {needle[1]} .\n"
                f"# Store and report {needle[1]} verbatim when queried.\n\n"
            )
        parts.append(make_code_block(start_idx + i))

    text = "".join(parts)
    actual = client.tokenize(text)

    # Fine-tune upwards or downwards to within +/- 2% (or +/- 6 tokens for small targets)
    tol = max(4, int(target_tokens * 0.015))
    idx_next = start_idx + n_blocks
    if actual < target_tokens - tol:
        while actual < target_tokens - tol:
            gap = target_tokens - actual
            if gap >= toks_per_block * 0.9:
                add_n = max(1, int(gap / toks_per_block))
                extra = "".join(make_code_block(idx_next + j) for j in range(add_n))
                idx_next += add_n
                parts.append(extra)
            else:
                # Pad with exact short deterministic comment words
                words_needed = max(1, int(gap * 0.75))
                pad = "# pad " + " ".join(f"w{idx_next}_{k}" for k in range(words_needed)) + "\n"
                idx_next += 1
                parts.append(pad)
            text = "".join(parts)
            actual = client.tokenize(text)
            if idx_next - (start_idx + n_blocks) > 4000:
                break
    elif actual > target_tokens + tol and len(parts) > 2:
        # Trim blocks from the tail (never trimming needle)
        while actual > target_tokens + tol and len(parts) > 2:
            if needle is not None and needle[1] in parts[-1]:
                break
            parts.pop()
            text = "".join(parts)
            actual = client.tokenize(text)
        # Top back up finely if needed
        while actual < target_tokens - tol:
            gap = target_tokens - actual
            words_needed = max(1, int(gap * 0.65))
            pad = "# fin " + " ".join(f"v{idx_next}_{k}" for k in range(words_needed)) + "\n"
            idx_next += 1
            parts.append(pad)
            text = "".join(parts)
            actual = client.tokenize(text)
            if gap < 4:
                break

    return text, actual


def build_exact_delta_message(client: BenchClient, target_tokens: int, turn_id: int) -> tuple[str, int]:
    """Deterministic user follow-up calibrated tightly to target_tokens (16..2048)."""
    prefix = f"Turn {turn_id} review note: verify checksum invariants and summarize delta items: "
    cur_toks = client.tokenize(prefix)
    if cur_toks >= target_tokens:
        return prefix, cur_toks

    chunks: list[str] = [prefix]
    idx = 0
    # Coarse add with deterministic code snippets for larger deltas
    while target_tokens - cur_toks > 160:
        chunks.append(make_code_block(9000 + turn_id * 100 + idx))
        idx += 1
        cur_toks = client.tokenize("".join(chunks))

    # Fine add with single-word tokens
    words: list[str] = []
    k = 0
    while cur_toks < target_tokens - 2:
        step = max(1, min(16, (target_tokens - cur_toks) // 2))
        for _ in range(step):
            words.append(f"item{k}")
            k += 1
        candidate = "".join(chunks) + " ".join(words) + "."
        cur_toks = client.tokenize(candidate)
        if k > 2000:
            break

    text = "".join(chunks) + (" ".join(words) + "." if words else "")
    return text, client.tokenize(text)


def ensure_ocr_test_image(assets_dir: Path) -> tuple[Path, str]:
    """Generates a deterministic 640x240 PNG with red border and crisp text 'CODE: 7840H'."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    img_path = assets_dir / "ocr_test_7840h.png"
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (640, 240), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Thick solid red border (14px)
    for b in range(14):
        draw.rectangle([b, b, 639 - b, 239 - b], outline=(220, 20, 20))

    font_big = None
    font_small = None
    for font_name in ["arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "consolab.ttf"]:
        try:
            font_big = ImageFont.truetype(font_name, 64)
            font_small = ImageFont.truetype(font_name, 34)
            break
        except Exception:
            continue
    if font_big is None:
        font_big = ImageFont.load_default()
        font_small = ImageFont.load_default()

    draw.text((88, 52), "CODE: 7840H", fill=(15, 15, 15), font=font_big)
    draw.text((88, 145), "BORDER: RED | ZEN4", fill=(180, 20, 20), font=font_small)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    img_path.write_bytes(raw)
    return img_path, base64.b64encode(raw).decode("ascii")


# ---------------------------------------------------------------------------
# Timing Extraction Helper
# ---------------------------------------------------------------------------
def summarize_timings(resp: dict[str, Any]) -> dict[str, Any]:
    t = resp.get("timings") or {}
    draft_n = t.get("draft_n", 0) or 0
    draft_acc = t.get("draft_n_accepted", 0) or 0
    prompt_n = t.get("prompt_n", 0) or 0
    cache_n = t.get("cache_n", 0) or 0
    total_prompt = prompt_n + cache_n
    return {
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "cache_hit_pct": round(100.0 * cache_n / total_prompt, 2) if total_prompt > 0 else 0.0,
        "prompt_ms": round(t.get("prompt_ms", 0.0) or 0.0, 2),
        "prompt_tok_s": round(t.get("prompt_per_second", 0.0) or 0.0, 2),
        "predicted_n": t.get("predicted_n", 0) or 0,
        "predicted_ms": round(t.get("predicted_ms", 0.0) or 0.0, 2),
        "decode_tok_s": round(t.get("predicted_per_second", 0.0) or 0.0, 2),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_accept_pct": round(100.0 * draft_acc / draft_n, 2) if draft_n > 0 else None,
        "client_ttft_s": resp.get("client_ttft_s"),
        "client_wall_s": resp.get("client_wall_s"),
    }


# ---------------------------------------------------------------------------
# Benchmark Suites
# ---------------------------------------------------------------------------
CRT_PROMPT = (
    "Solve the following system of congruences for the smallest positive integer x:\n"
    "  x ≡ 3 (mod 7)\n"
    "  x ≡ 5 (mod 11)\n"
    "  x ≡ 7 (mod 13)\n"
    "  x ≡ 2 (mod 5)\n"
    "Show the key steps concisely and end with a final line in the exact format: ANSWER: <integer>"
)
CRT_EXPECTED = "4427"

CODE_PARITY_PROMPT = (
    "from collections import OrderedDict\n\n"
    "class LRUCache:\n"
    "    \"\"\"O(1) Least-Recently-Used cache with strict capacity eviction.\"\"\"\n"
    "    def __init__(self, capacity: int) -> None:\n"
    "        if capacity <= 0:\n"
    "            raise ValueError('capacity must be positive')\n"
    "        self.capacity = capacity\n"
    "        self._store: OrderedDict[str, int] = OrderedDict()\n\n"
    "    def get(self, key: str) -> int:\n"
)


def run_quality_suite(
    client: BenchClient,
    vram: VramMonitor,
    golden_path: Path | None,
    save_golden_path: Path | None,
    code_only: bool = False,
) -> dict[str, Any]:
    print("[suite] quality (" + ("code parity only" if code_only else "temp=0 CRT math + deterministic code logprob parity") + ")...", flush=True)
    vram.reset_section()

    # 1. CRT Math (chat completions with reasoning, temp=0)
    if code_only:
        crt_resp = {"content": "", "timings": {}}
        crt_text = ""
        crt_pass = True
    else:
        crt_resp = client.stream_chat_completion({
            "model": MODEL_ALIAS,
            "messages": [
                {"role": "system", "content": "You are a precise mathematician. Verify every congruence before giving the final answer."},
                {"role": "user", "content": CRT_PROMPT},
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "min_p": 0.0,
            "seed": 42,
            "max_tokens": 2048,
        })
        crt_text = (crt_resp.get("content") or "").strip()
        crt_pass = bool(re.search(rf"\b{CRT_EXPECTED}\b", crt_text))

    # 2. Deterministic Code Generation (raw /v1/completions, temp=0, logprobs=5)
    code_resp = client.post_json("/v1/completions", {
        "model": MODEL_ALIAS,
        "prompt": CODE_PARITY_PROMPT,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "seed": 42,
        "max_tokens": 128,
        "logprobs": 5,
        "stream": False,
    })
    choice0 = (code_resp.get("choices") or [{}])[0]
    gen_text = choice0.get("text", "")
    lp_obj = choice0.get("logprobs") or {}
    lp_items = lp_obj.get("content") or []

    tokens_rec: list[dict[str, Any]] = []
    for item in lp_items:
        top_list = item.get("top_logprobs") or []
        tokens_rec.append({
            "id": item.get("id"),
            "token": item.get("token"),
            "logprob": item.get("logprob"),
            "top_logprobs": [
                {"id": t.get("id"), "token": t.get("token"), "logprob": t.get("logprob")}
                for t in top_list[:5]
            ],
        })

    code_payload = {
        "prompt": CODE_PARITY_PROMPT,
        "text": gen_text,
        "n_tokens": len(tokens_rec),
        "tokens": tokens_rec,
    }

    if save_golden_path is not None:
        save_golden_path.parent.mkdir(parents=True, exist_ok=True)
        save_golden_path.write_text(json.dumps({
            "saved_at": dt.datetime.now().isoformat(),
            "crt_expected": CRT_EXPECTED,
            "crt_pass": crt_pass,
            "crt_content": crt_text,
            "code": code_payload,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [golden] saved to {save_golden_path}", flush=True)

    parity: dict[str, Any] = {"golden_compared": False}
    if golden_path is not None and golden_path.exists():
        gdata = json.loads(golden_path.read_text(encoding="utf-8"))
        g_code = gdata["code"]
        g_toks = g_code["tokens"]
        n_cmp = min(len(g_toks), len(tokens_rec))
        exact_matches = 0
        lp_diffs: list[float] = []
        kl_vals: list[float] = []
        first_mismatch: dict[str, Any] | None = None

        for i in range(n_cmp):
            gt = g_toks[i]
            ct = tokens_rec[i]
            same = (gt.get("id") == ct.get("id")) if gt.get("id") is not None else (gt.get("token") == ct.get("token"))
            if same:
                exact_matches += 1
            elif first_mismatch is None:
                first_mismatch = {"index": i, "golden": gt.get("token"), "candidate": ct.get("token")}

            if gt.get("logprob") is not None and ct.get("logprob") is not None:
                lp_diffs.append(abs(float(gt["logprob"]) - float(ct["logprob"])))

            g_top = {x.get("id", x.get("token")): float(x["logprob"]) for x in (gt.get("top_logprobs") or []) if x.get("logprob") is not None}
            c_top = {x.get("id", x.get("token")): float(x["logprob"]) for x in (ct.get("top_logprobs") or []) if x.get("logprob") is not None}
            if g_top and c_top:
                g_max = max(g_top.values())
                g_probs_raw = {k: math.exp(v - g_max) for k, v in g_top.items()}
                g_sum = sum(g_probs_raw.values())
                g_probs = {k: v / g_sum for k, v in g_probs_raw.items()}
                c_floor = min(c_top.values()) - 2.0
                c_merged = {k: c_top.get(k, c_floor) for k in set(g_top) | set(c_top)}
                c_max = max(c_merged.values())
                c_probs_raw = {k: math.exp(v - c_max) for k, v in c_merged.items()}
                c_sum = sum(c_probs_raw.values())
                c_probs = {k: v / c_sum for k, v in c_probs_raw.items()}
                kl = sum(p * math.log(max(p, 1e-12) / max(c_probs.get(k, 1e-12), 1e-12)) for k, p in g_probs.items())
                kl_vals.append(max(0.0, kl))

        prefix_n = first_mismatch["index"] if first_mismatch is not None else n_cmp
        prefix_lp_diffs = lp_diffs[:prefix_n]
        prefix_kl_vals = kl_vals[:prefix_n]

        parity = {
            "golden_compared": True,
            "golden_path": str(golden_path),
            "exact_text_match": (gen_text == g_code["text"]),
            "tokens_matched": exact_matches,
            "tokens_total": max(len(g_toks), len(tokens_rec)),
            "token_match_pct": round(100.0 * exact_matches / max(1, max(len(g_toks), len(tokens_rec))), 2),
            "aligned_prefix_matched": prefix_n,
            "first_mismatch": first_mismatch,
            "top1_lp_mean_abs_diff": round(statistics.mean(prefix_lp_diffs), 6) if prefix_lp_diffs else None,
            "top1_lp_max_abs_diff": round(max(prefix_lp_diffs), 6) if prefix_lp_diffs else None,
            "top5_kl_mean": round(statistics.mean(prefix_kl_vals), 6) if prefix_kl_vals else None,
        }

    return {
        "crt_math": {
            "expected": CRT_EXPECTED,
            "pass": crt_pass,
            "content_tail": crt_text[-300:],
            "timings": summarize_timings(crt_resp),
        },
        "code_generation": {
            "n_tokens": len(tokens_rec),
            "text": gen_text,
            "tokens": tokens_rec,
            "timings": summarize_timings(code_resp),
            "parity": parity,
        },
        "peak_vram_mib": vram.get_section_peak(),
    }


def run_warm_ttft_suite(client: BenchClient, vram: VramMonitor) -> dict[str, Any]:
    """Incremental warm-turn TTFT on top of 8K cached ctx for deltas 16..2048."""
    print("[suite] warm_ttft (8K seed + incremental deltas 16,32,64,128,256,512,1024,2048)...", flush=True)
    vram.reset_section()

    base_text, base_toks = build_exact_token_text(client, 8192, "WARM-TTFT-SEED-8K", start_idx=100)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "You are a concise code reviewer. Reply in one short sentence."},
        {"role": "user", "content": base_text + "\nAcknowledge receipt with 'READY'."},
    ]
    seed_resp = client.stream_chat_completion({
        "model": MODEL_ALIAS,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": 8,
    })
    messages.append({"role": "assistant", "content": seed_resp.get("content") or "READY"})

    # Account for chat template + ~8 prior assistant tokens re-evaluated from last prompt checkpoint
    deltas = [16, 32, 64, 128, 256, 512, 1024, 2048]
    rows: list[dict[str, Any]] = []
    for i, d_tok in enumerate(deltas, start=1):
        user_target = max(4, d_tok - 16)
        if user_target <= 12:
            u_text = f"Check #{i}."
            est_tok = client.tokenize(u_text)
        else:
            u_text, est_tok = build_exact_delta_message(client, user_target, turn_id=i)
        messages.append({"role": "user", "content": u_text})
        resp = client.stream_chat_completion({
            "model": MODEL_ALIAS,
            "messages": messages,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "max_tokens": 8,
        })
        st = summarize_timings(resp)
        rows.append({
            "target_delta_tokens": d_tok,
            "est_delta_tokens": est_tok,
            **st,
        })
        print(
            f"  [warm_ttft] target={d_tok:4d} prompt_n={st['prompt_n']:4d} cache_n={st['cache_n']:5d} "
            f"prompt_ms={st['prompt_ms']:7.1f} ttft={st['client_ttft_s']}s pp={st['prompt_tok_s']:7.1f} t/s",
            flush=True,
        )
        messages.append({"role": "assistant", "content": resp.get("content") or "OK"})

    return {
        "seed_8k": {"est_tokens": base_toks, **summarize_timings(seed_resp)},
        "deltas": rows,
        "peak_vram_mib": vram.get_section_peak(),
    }


def run_prefill_suite(client: BenchClient, vram: VramMonitor, include_30k: bool = True) -> dict[str, Any]:
    print("[suite] prefill (cold 10K" + (" & 30K" if include_30k else "") + ")...", flush=True)
    vram.reset_section()
    out: dict[str, Any] = {}

    for label, target, max_tok, start_idx in (
        [("cold_10k", 10240, 128, 1000)]
        + ([("cold_30k", 30200, 192, 2000)] if include_30k else [])
    ):
        nonce = f"COLD-{label.upper()}-{int(time.time())}"
        body_text, est_tok = build_exact_token_text(client, target, nonce, start_idx=start_idx)
        resp = client.stream_chat_completion({
            "model": MODEL_ALIAS,
            "messages": [
                {"role": "system", "content": "You are a senior systems engineer."},
                {
                    "role": "user",
                    "content": (
                        f"[NONCE={nonce}]\n{body_text}\n\n"
                        "Summarize the common ring-buffer checksum pattern across these modules in 4 bullet points."
                    ),
                },
            ],
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "seed": 42,
            "max_tokens": max_tok,
        })
        st = summarize_timings(resp)
        out[label] = {"target_tokens": target, "est_tokens": est_tok, **st}
        print(
            f"  [prefill] {label}: prompt_n={st['prompt_n']} cache_n={st['cache_n']} "
            f"prompt_ms={st['prompt_ms']:.1f} ({st['prompt_tok_s']:.1f} t/s) "
            f"ttft={st['client_ttft_s']}s tg={st['decode_tok_s']:.2f} t/s",
            flush=True,
        )

    out["peak_vram_mib"] = vram.get_section_peak()
    return out


def run_rollback_suite(client: BenchClient, vram: VramMonitor) -> dict[str, Any]:
    """Tool-call parameter reorder rollback TTFT (tests </think> / <tool_call> decode checkpoints)."""
    print("[suite] rollback (10K ctx + reasoning + <tool_call> key reorder rollback)...", flush=True)
    vram.reset_section()

    nonce = f"ROLLBACK-{int(time.time())}"
    ctx_text, _ = build_exact_token_text(client, 9200, nonce, start_idx=3000)

    sys_msg = (
        "You are an autonomous coding agent. When writing a file, first reason carefully, "
        "then output EXACTLY one tool call block in this XML format:\n"
        "<tool_call>{\"name\": \"write_file\", \"arguments\": {\"path\": \"...\", \"mode\": \"w\", \"content\": \"...\"}}</tool_call>"
    )
    user_t1 = (
        f"[NONCE={nonce}]\n{ctx_text}\n\n"
        "Design a small Python ring-buffer helper module `ring_helper.py` (~15 lines) and emit the single "
        "<tool_call> JSON block with keys in exact order: path, mode, content."
    )

    t1_resp = client.stream_chat_completion({
        "model": MODEL_ALIAS,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_t1},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": 1024,
    })
    t1_content = t1_resp.get("content") or ""
    t1_reasoning = t1_resp.get("reasoning_content") or ""

    # Mutate JSON key ordering inside the assistant's tool call (mimicking client JSON canonicalization)
    reordered_content = t1_content
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", t1_content, flags=re.DOTALL)
    reordered_ok = False
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj.get("arguments"), dict):
                args_dict = obj["arguments"]
                # Reverse argument key order deterministically
                rev_args = {k: args_dict[k] for k in reversed(list(args_dict.keys()))}
                obj["arguments"] = rev_args
            new_json = json.dumps(obj, ensure_ascii=False)
            reordered_content = t1_content[: m.start(1)] + new_json + t1_content[m.end(1) :]
            reordered_ok = (reordered_content != t1_content)
        except Exception:
            pass
    if not reordered_ok:
        # Guarantee a controlled suffix mutation right after </think> (in assistant content)
        reordered_content = t1_content + "\n<!-- canonicalized-tool-args -->"

    # Reconstruct Turn 2 preserving reasoning prefix (via raw assistant text or chat message)
    # Note: llama-server chat template strips reasoning_content on prior turns if passed as content only,
    # UNLESS we test the exact /v1/chat/completions client replay OR raw /completion rollback!
    # Wait: Singularity / Anthropic clients send assistant content back, causing mismatch right at </think>/<tool_call>.
    # Let's include reasoning_content in assistant message if present so template preserves prefix up to </think>
    # (matching llama.cpp deepseek-r1/qwen4 reasoning template behavior when thinking is retained).
    asst_msg: dict[str, Any] = {"role": "assistant", "content": reordered_content}
    if t1_reasoning:
        asst_msg["reasoning_content"] = t1_reasoning

    t2_resp = client.stream_chat_completion({
        "model": MODEL_ALIAS,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_t1},
            asst_msg,
            {"role": "user", "content": "<tool_response>Wrote ring_helper.py (OK).</tool_response>\nNow write 2 concise unit tests."},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": 256,
    })

    st1 = summarize_timings(t1_resp)
    st2 = summarize_timings(t2_resp)
    print(
        f"  [rollback] T1: pp={st1['prompt_n']} ({st1['prompt_tok_s']} t/s) tg={st1['decode_tok_s']} t/s | "
        f"T2: cache={st2['cache_n']} ({st2['cache_hit_pct']}%) pp={st2['prompt_n']} "
        f"ttft={st2['client_ttft_s']}s tg={st2['decode_tok_s']} t/s",
        flush=True,
    )
    return {
        "reordered_json_matched": reordered_ok,
        "turn1": st1,
        "turn2_rollback": st2,
        "peak_vram_mib": vram.get_section_peak(),
    }


def run_decode_suite(client: BenchClient, vram: VramMonitor, include_5turn: bool = True) -> dict[str, Any]:
    """12K realistic coding (temp=1.0 xhigh + temp=0) + 5-turn agentic session (10K -> 50K)."""
    print("[suite] decode (12K coding xhigh + temp=0" + (" + 5-turn 10K->50K session" if include_5turn else "") + ")...", flush=True)
    vram.reset_section()
    out: dict[str, Any] = {}

    # 1. 12K realistic coding (temp=1.0 xhigh)
    nonce12 = f"CODING12K-{int(time.time())}"
    ctx12, est12 = build_exact_token_text(client, 12000, nonce12, start_idx=4000)
    msgs12 = [
        {"role": "system", "content": "You are a principal Python systems engineer. Write clean, production-grade code."},
        {
            "role": "user",
            "content": (
                f"[NONCE={nonce12}]\n{ctx12}\n\n"
                "Based on the TaskScheduler ring-buffer conventions above, implement a complete thread-safe "
                "`TokenBucketLimiter` and `AsyncBatchDispatcher` in Python with type annotations and 3 pytest tests."
            ),
        },
    ]
    r_xhigh = client.stream_chat_completion({
        "model": MODEL_ALIAS,
        "messages": msgs12,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "seed": 42,
        "max_tokens": 1024,
    })
    st_xh = summarize_timings(r_xhigh)
    out["coding_12k_xhigh"] = {"est_tokens": est12, **st_xh}
    print(
        f"  [decode] 12K xhigh: pp={st_xh['prompt_n']} ({st_xh['prompt_tok_s']} t/s) "
        f"tg={st_xh['decode_tok_s']} t/s (n={st_xh['predicted_n']}, acc={st_xh['draft_accept_pct']}%)",
        flush=True,
    )

    # 2. 12K warm follow-up at temp=0 (deterministic throughput comparison)
    msgs12_t0 = list(msgs12) + [
        {"role": "assistant", "content": r_xhigh.get("content") or "Implemented."},
        {"role": "user", "content": "Add an exponential backoff retry decorator with jitter and write a brief complexity note."},
    ]
    r_t0 = client.stream_chat_completion({
        "model": MODEL_ALIAS,
        "messages": msgs12_t0,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": 512,
    })
    st_t0 = summarize_timings(r_t0)
    out["coding_12k_warm_temp0"] = st_t0
    print(
        f"  [decode] 12K temp=0: cache={st_t0['cache_n']} pp={st_t0['prompt_n']} ttft={st_t0['client_ttft_s']}s "
        f"tg={st_t0['decode_tok_s']} t/s (n={st_t0['predicted_n']}, acc={st_t0['draft_accept_pct']}%)",
        flush=True,
    )

    # 3. 5-Turn Agentic Session (10K -> 20K -> 30K -> 40K -> 50K)
    if include_5turn:
        nonce5 = f"AGENTIC5T-{int(time.time())}"
        session_msgs: list[dict[str, str]] = [
            {"role": "system", "content": "You are a thorough systems debugging agent analyzing multi-file repository snapshots."},
        ]
        turns: list[dict[str, Any]] = []
        turn_prompts = [
            "Inspect batch 1 modules and identify any integer overflow or wrap-around edge cases.",
            "Here is batch 2 from the repository. Compare its stride distribution against batch 1 and suggest a refactor.",
            "Batch 3 files loaded. Design a unified base class that eliminates duplication across all three batches.",
            "Batch 4 files loaded. Specify a zero-allocation benchmark harness for these schedulers.",
            "Final batch 5 loaded. Provide a consolidated migration checklist across all 5 batches.",
        ]
        for t_idx in range(5):
            chunk_toks = 10000 if t_idx == 0 else 9500
            chunk_text, _ = build_exact_token_text(
                client, chunk_toks, f"{nonce5}-T{t_idx+1}", start_idx=5000 + t_idx * 400
            )
            session_msgs.append({
                "role": "user",
                "content": f"[SESSION={nonce5} TURN={t_idx+1}]\n{chunk_text}\n\n{turn_prompts[t_idx]}",
            })
            resp = client.stream_chat_completion({
                "model": MODEL_ALIAS,
                "messages": session_msgs,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "seed": 42 + t_idx,
                "max_tokens": 512,
            })
            st = summarize_timings(resp)
            turns.append({"turn": t_idx + 1, **st})
            print(
                f"  [5turn] T{t_idx+1}: cache={st['cache_n']:5d} pp={st['prompt_n']:5d} "
                f"ttft={st['client_ttft_s']}s ({st['prompt_tok_s']:6.1f} t/s) "
                f"tg={st['decode_tok_s']:5.2f} t/s (acc={st['draft_accept_pct']}%)",
                flush=True,
            )
            session_msgs.append({"role": "assistant", "content": resp.get("content") or "Noted."})

        ttfts = [t["client_ttft_s"] for t in turns if t["client_ttft_s"] is not None]
        warm_ttfts = [t["client_ttft_s"] for t in turns[1:] if t["client_ttft_s"] is not None]
        tot_pred = sum(t["predicted_n"] for t in turns)
        tot_pred_ms = sum(t["predicted_ms"] for t in turns)
        out["agentic_5turn_10k_to_50k"] = {
            "turns": turns,
            "avg_ttft_s": round(statistics.mean(ttfts), 3) if ttfts else None,
            "warm_avg_ttft_s": round(statistics.mean(warm_ttfts), 3) if warm_ttfts else None,
            "weighted_decode_tok_s": round(1000.0 * tot_pred / tot_pred_ms, 2) if tot_pred_ms > 0 else None,
            "mean_decode_tok_s": round(statistics.mean(t["decode_tok_s"] for t in turns), 2),
        }

    out["peak_vram_mib"] = vram.get_section_peak()
    return out


def run_needle_suite(client: BenchClient, vram: VramMonitor, which: str = "both") -> dict[str, Any]:
    print(f"[suite] needle ({which} @ -c 262144)...", flush=True)
    vram.reset_section()
    out: dict[str, Any] = {}

    all_specs = [
        ("needle_100k", 100000, "NEEDLE-RTX4060-ZEN4-94721", 10000),
        ("needle_200k", 200000, "NEEDLE-QWEN4-256K-83104", 20000),
    ]
    specs = [s for s in all_specs if which == "both" or s[0] == which]
    for label, target, passkey, start_idx in specs:
        nonce = f"{label.upper()}-{int(time.time())}"
        haystack, est_tok = build_exact_token_text(
            client, target, nonce, start_idx=start_idx, needle=(0.5, passkey)
        )
        resp = client.stream_chat_completion({
            "model": MODEL_ALIAS,
            "messages": [
                {"role": "system", "content": "You are a precise needle-in-a-haystack retrieval assistant."},
                {
                    "role": "user",
                    "content": (
                        f"[NONCE={nonce}]\n{haystack}\n\n"
                        "What is the exact verified secret audit passkey recorded inside the corpus above? "
                        "State the passkey verbatim first, then briefly describe the recurring TaskScheduler structure in 120 words."
                    ),
                },
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "max_tokens": 256,
        })
        txt = (resp.get("content") or "") + "\n" + (resp.get("reasoning_content") or "")
        found = passkey in txt
        st = summarize_timings(resp)
        out[label] = {
            "target_tokens": target,
            "est_tokens": est_tok,
            "passkey": passkey,
            "needle_found": found,
            "content_preview": (resp.get("content") or "")[:300],
            **st,
        }
        print(
            f"  [needle] {label}: prompt_n={st['prompt_n']} pp={st['prompt_tok_s']} t/s "
            f"({st['prompt_ms']/1000.0:.1f}s) tg={st['decode_tok_s']} t/s needle={found}",
            flush=True,
        )

    out["peak_vram_mib"] = vram.get_section_peak()
    return out


def run_vision_suite(client: BenchClient, vram: VramMonitor, assets_dir: Path) -> dict[str, Any]:
    print("[suite] vision (/v1/messages Anthropic SSE OCR, 0 extra VRAM check)...", flush=True)
    img_path, b64 = ensure_ocr_test_image(assets_dir)
    vram_before = vram.reset_section()

    resp = client.stream_anthropic_messages({
        "model": MODEL_ALIAS,
        "max_tokens": 256,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": "Read the exact alphanumeric code and border color shown in this image. Be concise.",
                    },
                ],
            }
        ],
    })
    vram_peak = vram.get_section_peak()
    combined = (resp.get("text", "") + " " + resp.get("thinking", "")).lower()
    ocr_code_ok = "7840h" in combined
    ocr_color_ok = "red" in combined or "红" in combined
    passed = ocr_code_ok and ocr_color_ok and resp.get("sse_events", 0) > 0
    print(
        f"  [vision] pass={passed} events={resp['sse_events']} ttft={resp['client_ttft_s']}s "
        f"wall={resp['client_wall_s']}s vram_delta={vram_peak - vram_before} MiB",
        flush=True,
    )
    return {
        "pass": passed,
        "ocr_code_ok": ocr_code_ok,
        "ocr_color_ok": ocr_color_ok,
        "image_path": str(img_path),
        "sse_events": resp["sse_events"],
        "client_ttft_s": resp["client_ttft_s"],
        "client_wall_s": resp["client_wall_s"],
        "text": resp.get("text", "")[:300],
        "vram_before_mib": vram_before,
        "peak_vram_mib": vram_peak,
        "vram_delta_mib": vram_peak - vram_before,
    }


def run_wddm_ckpt_suite(client: BenchClient, vram: VramMonitor) -> dict[str, Any]:
    """Rapid checkpoint creation/eviction/rotation stress (>6 checkpoints rotated)."""
    print("[suite] wddm_ckpt (10 rapid checkpoint-creating turns + 3 suffix rollbacks)...", flush=True)
    vram.reset_section()
    t_start = dt.datetime.now()

    nonce = f"WDDMCKPT-{int(time.time())}"
    seed_txt, _ = build_exact_token_text(client, 4096, nonce, start_idx=8000)
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": "You are a concise assistant. Think briefly, then answer in 2 sentences."},
        {"role": "user", "content": f"[NONCE={nonce}]\n{seed_txt}\nGive a 2-sentence overview."},
    ]
    turn_stats: list[dict[str, Any]] = []
    for k in range(10):
        if k > 0:
            # Every 3rd turn, slightly modify the last assistant reply to force checkpoint rollback + eviction
            if k % 3 == 0 and len(msgs) >= 2 and msgs[-1]["role"] == "assistant":
                msgs[-1]["content"] = msgs[-1]["content"] + f" [rev-{k}]"
            msgs.append({
                "role": "user",
                "content": f"Checkpoint rotation turn {k}: verify invariant #{k*17} and explain in 2 sentences.",
            })
        resp = client.stream_chat_completion({
            "model": MODEL_ALIAS,
            "messages": msgs,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42 + k,
            "max_tokens": 180,
        })
        st = summarize_timings(resp)
        turn_stats.append({"turn": k + 1, "rollback_injected": (k > 0 and k % 3 == 0), **st})
        msgs.append({"role": "assistant", "content": resp.get("content") or f"Invariant #{k*17} verified."})

    nv_ev = count_nvlddmkm_153(t_start)
    print(
        f"  [wddm_ckpt] 10 turns complete, peak_vram={vram.get_section_peak()} MiB, "
        f"nvlddmkm_153={nv_ev['count']}",
        flush=True,
    )
    return {
        "turns_completed": len(turn_stats),
        "turns": turn_stats,
        "nvlddmkm_153_during_stress": nv_ev,
        "peak_vram_mib": vram.get_section_peak(),
    }


# ---------------------------------------------------------------------------
# Log & Profile Parser
# ---------------------------------------------------------------------------
ERROR_PATTERNS = [
    re.compile(r"ggml_cuda_error", re.I),
    re.compile(r"CUDA error", re.I),
    re.compile(r"cudaMemcpy.*failed", re.I),
    re.compile(r"cuMemcpy.*failed", re.I),
    re.compile(r"GGML_ASSERT", re.I),
    re.compile(r"out of memory", re.I),
    re.compile(r"Segmentation fault|SIGSEGV", re.I),
    re.compile(r"unhandled exception", re.I),
]


def parse_server_log(log_path: Path) -> dict[str, Any]:
    if not log_path.exists():
        return {"error": "log missing"}
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()

    errors: list[str] = []
    step_profs: list[dict[str, Any]] = []
    sched_profs: list[dict[str, Any]] = []
    moe_profs: list[dict[str, Any]] = []
    moe_stats: list[dict[str, Any]] = []
    mem_lines: list[str] = []
    lw_lines: list[str] = []
    ckpt_lines: list[str] = []
    dio_lines: list[str] = []

    re_step = re.compile(
        r"\[STEP_PROF\]\s+n=(\d+)\s+avg_ms:\s+"
        r"draft=([\d.]+)\s+ckpt=([\d.]+)\s+tgt_proc=([\d.]+)\s+tgt_sync=([\d.]+)\s+"
        r"spec_proc=([\d.]+)\s+clone=([\d.]+)\s+verify=([\d.]+)\s+post=([\d.]+)\s+"
        r"other=([\d.]+)\s+SUM=([\d.]+)"
    )
    re_sched = re.compile(
        r"sched_profile\[(\d+),\s*win=(\d+)\]:\s+total=([\d.]+) ms/step \| "
        r"cpu0\(PLE\)=([\d.]+),\s+cpu_moe=([\d.]+),\s+gpu_launch=([\d.]+),\s+"
        r"wcopy\(moe_cache\)=([\d.]+),\s+ocopy=([\d.]+),\s+sync=([\d.]+) ms/step"
        r"(?:\s+\(skip_cpu=([\d.]+)/step\))?"
    )
    re_moe_prof = re.compile(
        r"llama_moe_cache: profile:\s+sel_sync=([\d.]+) ms,\s+plan=([\d.]+) ms,\s+"
        r"pin_up=([\d.]+) ms \(([\d.]+) MiB\),\s+unpin_up=([\d.]+) ms \(([\d.]+) MiB\),\s+"
        r"smap=([\d.]+) ms,\s+prefill_stage=([\d.]+) ms \(([\d.]+) MiB,\s+([\d.]+) GB/s\)"
    )
    re_moe_stat = re.compile(
        r"llama_moe_cache:\s+(\S+):\s+hits = (\d+), misses = (\d+) \((\d+) on the CPU\), "
        r"hit rate = ([\d.]+)%, uploaded = ([\d.]+) MiB"
    )

    for ln in lines:
        for pat in ERROR_PATTERNS:
            if pat.search(ln):
                errors.append(ln[:300])
                break

        m = re_step.search(ln)
        if m:
            step_profs.append({
                "n": int(m.group(1)),
                "draft_ms": float(m.group(2)),
                "ckpt_ms": float(m.group(3)),
                "tgt_proc_ms": float(m.group(4)),
                "tgt_sync_ms": float(m.group(5)),
                "spec_proc_ms": float(m.group(6)),
                "clone_ms": float(m.group(7)),
                "verify_ms": float(m.group(8)),
                "post_ms": float(m.group(9)),
                "other_ms": float(m.group(10)),
                "sum_ms": float(m.group(11)),
            })

        m = re_sched.search(ln)
        if m:
            sched_profs.append({
                "step": int(m.group(1)),
                "win": int(m.group(2)),
                "total_ms": float(m.group(3)),
                "cpu0_ple_ms": float(m.group(4)),
                "cpu_moe_ms": float(m.group(5)),
                "gpu_launch_ms": float(m.group(6)),
                "wcopy_ms": float(m.group(7)),
                "ocopy_ms": float(m.group(8)),
                "sync_ms": float(m.group(9)),
                "skip_cpu_per_step": float(m.group(10)) if m.group(10) else 0.0,
            })

        m = re_moe_prof.search(ln)
        if m:
            moe_profs.append({
                "sel_sync_ms": float(m.group(1)),
                "plan_ms": float(m.group(2)),
                "pin_up_ms": float(m.group(3)),
                "pin_up_mib": float(m.group(4)),
                "unpin_up_ms": float(m.group(5)),
                "unpin_up_mib": float(m.group(6)),
                "smap_ms": float(m.group(7)),
                "prefill_stage_ms": float(m.group(8)),
                "prefill_stage_mib": float(m.group(9)),
                "prefill_stage_gbs": float(m.group(10)),
            })

        m = re_moe_stat.search(ln)
        if m:
            moe_stats.append({
                "device": m.group(1),
                "hits": int(m.group(2)),
                "misses": int(m.group(3)),
                "cpu_misses": int(m.group(4)),
                "hit_rate_pct": float(m.group(5)),
                "uploaded_mib": float(m.group(6)),
            })

        if any(k in ln for k in ("CUDA0 compute buffer", "CUDA0 KV buffer", "CUDA0 model buffer", "CUDA0 output buffer", "layer_inp", "moe_cache", "CUDA_Host", "pinned", "MiB")):
            if len(mem_lines) < 120 and ("buffer" in ln or "pinned" in ln or "moe_cache" in ln or "layer_inp" in ln):
                mem_lines.append(ln.strip())
        if "borrow_begin" in ln or "layerwise" in ln.lower() or "lw_" in ln.lower():
            if len(lw_lines) < 60:
                lw_lines.append(ln.strip())
        if "checkpoint" in ln.lower() and ("created" in ln.lower() or "restor" in ln.lower() or "decode_ckpt" in ln.lower()):
            if len(ckpt_lines) < 60:
                ckpt_lines.append(ln.strip())
        if "direct I/O:" in ln:
            dio_lines.append(ln.strip())

    # Aggregate steady-state step profile if available
    step_summary: dict[str, Any] = {}
    if step_profs:
        keys = ["draft_ms", "ckpt_ms", "tgt_proc_ms", "tgt_sync_ms", "spec_proc_ms", "clone_ms", "verify_ms", "post_ms", "other_ms", "sum_ms"]
        step_summary = {
            "samples": len(step_profs),
            "mean": {k: round(statistics.mean(x[k] for x in step_profs), 2) for k in keys},
            "median": {k: round(statistics.median(x[k] for x in step_profs), 2) for k in keys},
            "min_sum_ms": min(x["sum_ms"] for x in step_profs),
            "max_sum_ms": max(x["sum_ms"] for x in step_profs),
        }

    return {
        "error_count": len(errors),
        "errors": errors[:20],
        "step_profile_summary": step_summary,
        "step_profile_samples": step_profs,
        "sched_profile_samples": sched_profs,
        "moe_cache_profile": moe_profs,
        "moe_cache_stats": moe_stats,
        "memory_lines": mem_lines,
        "layerwise_lines": lw_lines,
        "checkpoint_lines": ckpt_lines,
        "direct_io_lines": dio_lines,
    }


# ---------------------------------------------------------------------------
# Argument Override Helper
# ---------------------------------------------------------------------------
def apply_arg_overrides(args: list[str], overrides: list[str], extra_args: list[str]) -> list[str]:
    out = list(args)
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"Invalid --override-arg '{ov}', expected FLAG=VALUE")
        flag, val = ov.split("=", 1)
        replaced = False
        for i in range(len(out)):
            if out[i] == flag and i + 1 < len(out):
                out[i + 1] = val
                replaced = True
                break
        if not replaced:
            out.extend([flag, val])
    out.extend(extra_args)
    return out


# ---------------------------------------------------------------------------
# Main Entry
# ---------------------------------------------------------------------------
ALL_CLEAN_SUITES = ["quality", "warm_ttft", "prefill", "rollback", "decode", "vision", "wddm_ckpt", "needle"]
CORE_SUITES = ["quality", "warm_ttft", "prefill", "rollback", "decode", "vision"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Reproducible Benchmark & Profiling Harness")
    ap.add_argument("--preset", choices=["prod", "exp", "stock-bare", "stock-best", "stock-mtp"], default="prod")
    ap.add_argument("--bin", dest="binary", default=None, help="Path to llama-server.exe (overrides preset default)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--draft", default=DEFAULT_DRAFT)
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ)
    ap.add_argument("--ctx-size", type=int, default=262144)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--suites", default="all", help="Comma-separated: all,core,profile,quality,warm_ttft,prefill,rollback,decode,vision,wddm_ckpt,needle")
    ap.add_argument("--tag", default=None, help="Run label included in output filenames")
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--assets-dir", default=DEFAULT_ASSETS_DIR)
    ap.add_argument("--golden", default=None, help="Path to golden JSON for temp=0 quality parity comparison")
    ap.add_argument("--save-golden", default=None, help="Save temp=0 quality output as golden JSON")
    ap.add_argument("--extra-env", action="append", default=[], help="KEY=VAL env override (repeatable)")
    ap.add_argument("--unset-env", action="append", default=[], help="Env var to remove from preset (repeatable)")
    ap.add_argument("--override-arg", action="append", default=[], help="FLAG=VAL CLI arg override (repeatable)")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra CLI arg token (repeatable)")
    ap.add_argument("--no-30k", action="store_true", help="Skip 30K inside prefill suite for fast A/B")
    ap.add_argument("--no-5turn", action="store_true", help="Skip 5-turn 10K->50K inside decode suite for fast A/B")
    args = ap.parse_args()

    # Resolve suites
    raw_suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    suites: list[str] = []
    for s in raw_suites:
        if s == "all":
            suites.extend(ALL_CLEAN_SUITES)
        elif s == "core":
            suites.extend(CORE_SUITES)
        else:
            suites.append(s)
    # Deduplicate preserving order
    suites = list(dict.fromkeys(suites))
    is_profile_mode = ("profile" in suites)

    # Resolve binary, CLI args, env
    if args.preset == "prod":
        binary = args.binary or DEFAULT_PROD_BIN
        cli_args = build_prod_args(args.model, args.draft, args.mmproj, args.host, args.port, args.ctx_size)
        env_map = dict(PROD_ENV)
    elif args.preset == "exp":
        binary = args.binary or DEFAULT_EXP_BIN
        cli_args = build_prod_args(args.model, args.draft, args.mmproj, args.host, args.port, args.ctx_size)
        env_map = dict(PROD_ENV)
    elif args.preset == "stock-bare":
        if not args.binary:
            raise ValueError("--bin is required for --preset stock-bare")
        binary = args.binary
        cli_args = build_stock_bare_args(args.model, args.mmproj, args.host, args.port, args.ctx_size)
        env_map = {}
    elif args.preset == "stock-best":
        if not args.binary:
            raise ValueError("--bin is required for --preset stock-best")
        binary = args.binary
        cli_args = build_stock_best_args(args.model, args.draft, args.mmproj, args.host, args.port, args.ctx_size)
        env_map = {}
    elif args.preset == "stock-mtp":
        if not args.binary:
            raise ValueError("--bin is required for --preset stock-mtp")
        binary = args.binary
        cli_args = build_stock_mtp_args(args.model, args.mmproj, args.host, args.port, args.ctx_size)
        env_map = {}
    else:
        raise ValueError(f"Unknown preset: {args.preset}")

    for k in args.unset_env:
        env_map.pop(k, None)
    for kv in args.extra_env:
        if "=" not in kv:
            raise ValueError(f"Invalid --extra-env '{kv}', expected KEY=VAL")
        k, v = kv.split("=", 1)
        env_map[k] = v

    if is_profile_mode:
        env_map.setdefault("LLAMA_MOE_CACHE_PROFILE", "1")
        env_map.setdefault("LLAMA_MOE_CACHE_LOG_EVERY", "25")
        env_map.setdefault("LLAMA_STEP_PROFILE", "10")
        env_map.setdefault("LLAMA_LOG_COMPUTE_TOP", "1")
        if "-lv" not in cli_args:
            cli_args.extend(["-lv", "4"])

    cli_args = apply_arg_overrides(cli_args, args.override_arg, args.extra_arg)

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = args.tag or f"{args.preset}_{'-'.join(suites[:3])}"
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)
    run_id = f"{safe_tag}_{ts}"

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / f"{run_id}.server.log"
    json_path = results_dir / f"{run_id}.json"

    run_start_dt = dt.datetime.now()
    gpu_before = get_gpu_info()
    print(f"=== Run {run_id} ===", flush=True)
    print(f"Binary : {binary}", flush=True)
    print(f"Preset : {args.preset} | Suites: {suites}", flush=True)
    print(f"GPU pre: {gpu_before}", flush=True)

    vram_mon = VramMonitor(interval_s=0.15)
    server = ServerManager(binary, cli_args, env_map, log_path, args.host, args.port)
    suite_results: dict[str, Any] = {}
    fatal_error: str | None = None

    try:
        vram_mon.start()
        server.start()
        print(
            f"[server] ready in {server.boot_time_s:.2f}s | idle_vram={server.idle_vram_mib} MiB",
            flush=True,
        )
        client = BenchClient(args.host, args.port)
        golden_p = Path(args.golden) if args.golden else None
        save_golden_p = Path(args.save_golden) if args.save_golden else None

        for s in suites:
            if s == "profile":
                suite_results["warm_ttft"] = run_warm_ttft_suite(client, vram_mon)
                suite_results["prefill"] = run_prefill_suite(client, vram_mon, include_30k=False)
                suite_results["decode"] = run_decode_suite(client, vram_mon, include_5turn=False)
            elif s == "quality":
                suite_results["quality"] = run_quality_suite(client, vram_mon, golden_p, save_golden_p, code_only=False)
            elif s == "quality_code":
                suite_results["quality"] = run_quality_suite(client, vram_mon, golden_p, save_golden_p, code_only=True)
            elif s == "warm_ttft":
                suite_results["warm_ttft"] = run_warm_ttft_suite(client, vram_mon)
            elif s == "prefill":
                suite_results["prefill"] = run_prefill_suite(client, vram_mon, include_30k=not args.no_30k)
            elif s == "rollback":
                suite_results["rollback"] = run_rollback_suite(client, vram_mon)
            elif s == "decode":
                suite_results["decode"] = run_decode_suite(client, vram_mon, include_5turn=not args.no_5turn)
            elif s == "vision":
                suite_results["vision"] = run_vision_suite(client, vram_mon, Path(args.assets_dir))
            elif s == "wddm_ckpt":
                suite_results["wddm_ckpt"] = run_wddm_ckpt_suite(client, vram_mon)
            elif s == "needle":
                suite_results["needle"] = run_needle_suite(client, vram_mon, which="both")
            elif s == "needle_100k":
                suite_results["needle"] = run_needle_suite(client, vram_mon, which="needle_100k")
            elif s == "needle_200k":
                suite_results["needle"] = run_needle_suite(client, vram_mon, which="needle_200k")
            else:
                raise ValueError(f"Unknown suite: {s}")
    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
        print(f"[FATAL] {fatal_error}", file=sys.stderr, flush=True)
    finally:
        server.stop()
        vram_mon.stop()

    post_stray = list_stray_servers()
    nv_ev_total = count_nvlddmkm_153(run_start_dt)
    log_info = parse_server_log(log_path)

    peak_vram = vram_mon.global_peak
    gates = {
        "fatal_error_none": fatal_error is None,
        "vram_under_cap": (0 < peak_vram <= VRAM_GATE_MIB),
        "post_vram_zero": (server.post_vram_mib == 0),
        "no_stray_processes": (len(post_stray) == 0),
        "zero_nvlddmkm_153": (nv_ev_total.get("count") == 0),
        "zero_server_log_errors": (log_info.get("error_count") == 0),
    }
    if "quality" in suite_results:
        q = suite_results["quality"]
        gates["quality_crt_pass"] = bool(q["crt_math"]["pass"])
        if q["code_generation"]["parity"].get("golden_compared"):
            gates["quality_code_exact_match"] = bool(q["code_generation"]["parity"]["exact_text_match"])
    if "vision" in suite_results:
        gates["vision_ocr_pass"] = bool(suite_results["vision"]["pass"])
    if "needle" in suite_results:
        for k, v in suite_results["needle"].items():
            if isinstance(v, dict) and "needle_found" in v:
                gates[f"{k}_pass"] = bool(v["needle_found"])

    all_pass = all(gates.values())

    report = {
        "run_id": run_id,
        "timestamp_start": run_start_dt.isoformat(),
        "timestamp_end": dt.datetime.now().isoformat(),
        "preset": args.preset,
        "suites": suites,
        "host_env": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "gpu_pre": gpu_before,
        },
        "config": {
            "binary": binary,
            "binary_sha256": sha256_file_head_tail(binary),
            "model": args.model,
            "draft": args.draft if args.preset not in ("stock-bare", "stock-mtp") else None,
            "mmproj": args.mmproj,
            "cli_args": cli_args,
            "env": env_map,
        },
        "lifecycle": {
            "pre_vram_mib": server.pre_vram_mib,
            "boot_time_s": server.boot_time_s,
            "idle_vram_mib": server.idle_vram_mib,
            "peak_vram_mib": peak_vram,
            "vram_gate_mib": VRAM_GATE_MIB,
            "post_vram_mib": server.post_vram_mib,
            "post_stray_processes": post_stray,
            "nvlddmkm_153": nv_ev_total,
        },
        "fatal_error": fatal_error,
        "gates": gates,
        "overall_pass": all_pass,
        "results": suite_results,
        "server_log_path": str(log_path),
        "server_log_analysis": log_info,
    }

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Summary ({run_id}) ===", flush=True)
    print(f"JSON   : {json_path}", flush=True)
    print(f"Log    : {log_path}", flush=True)
    print(
        f"VRAM   : pre={server.pre_vram_mib} idle={server.idle_vram_mib} "
        f"peak={peak_vram}/{VRAM_GATE_MIB} post={server.post_vram_mib} MiB",
        flush=True,
    )
    print(f"Events : nvlddmkm_153={nv_ev_total['count']} log_errors={log_info.get('error_count')}", flush=True)
    print(f"Gates  : {'PASS' if all_pass else 'FAIL'} -> {gates}", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
