@echo off
setlocal
chcp 65001 >nul
title Qwen4-35B-A3B GSQ-RCO (Elastic 256K + DFlash-2 MXFP4 + Async LW-2 + Zen4/sm89 + xhigh)

if not defined BASE_DIR (
    set "BASE_DIR=%~dp0"
    if not exist "%~dp0bin-zen4\llama-server.exe" (
        if exist "%~dp0..\bin-zen4\llama-server.exe" set "BASE_DIR=%~dp0..\"
    )
)
if not "%BASE_DIR:~-1%"=="\" set "BASE_DIR=%BASE_DIR%\"

set "BIN=%BASE_DIR%bin-zen4\llama-server.exe"
set "MODEL=%BASE_DIR%models\GSQ-RCO\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
set "MODEL2=%BASE_DIR%models\GSQ-RCO\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
set "DRAFT=%BASE_DIR%models\GSQ-RCO\dflash2-Qwen4-35B-A3B-MXFP4.gguf"
set "MMPROJ=%BASE_DIR%models\GSQ-RCO\mmproj-Qwen4-35B-A3B-BF16.gguf"

if not exist "%BIN%" (
    echo [ERROR] llama-server.exe not found:
    echo   %BIN%
    echo.
    echo Copy this script into the deployment root containing bin-zen4\ and models\,
    echo or set BASE_DIR before running, e.g.: set BASE_DIR=D:\llm\qwen4
    echo.
    pause
    exit /b 1
)
for %%F in ("%MODEL%" "%MODEL2%" "%DRAFT%" "%MMPROJ%") do (
    if not exist %%F (
        echo [ERROR] Required GGUF file not found:
        echo   %%~F
        echo.
        echo Place all 4 GGUF files under: %BASE_DIR%models\GSQ-RCO\
        echo.
        pause
        exit /b 1
    )
)

set "GGML_CUDA_WDDM_FLUSH=1"
set "GGML_CUDA_INDEXER_SMALL_TILE=1"
set "GGML_CUDA_TOP_K_CUB_MAX_ROWS=1"
set "LLAMA_KV_GROW=1"
set "LLAMA_DFLASH2_TOP_P=0.0"
set "LLAMA_DECODE_CKPT=1"
set "LLAMA_LAYERWISE_PREFILL=1"
set "LLAMA_LAYERWISE_SLOTS=2"
set "LLAMA_LAYERWISE_BORROW_CACHE=1"
set "LLAMA_LAYERWISE_ASYNC_UPLOAD=1"
set "LLAMA_LAYERWISE_MIN_TOKENS=768"
set "LLAMA_SPARSE_UBATCH=31"
set "LLAMA_LAYER_INP_RING=1"
set "LLAMA_MOE_REDUCE_SPLIT=1"
set "LLAMA_SCHED_SKIP_EMPTY_CPU_MOE=1"
set "LLAMA_MOE_CACHE_DIRECT_IO=2"
set "LLAMA_MOE_CACHE_PREFILL_WARM=1"
set "LLAMA_MOE_CACHE_PREFILL_STAGE_MIB=32"
set "LLAMA_MOE_CACHE_PREFILL_THREADS=6"
set "LLAMA_MOE_CACHE_PREFILL_CPU_SHARE=1.0"
set "LLAMA_SCHED_DEFER_HOST_SYNC=1"
set "LLAMA_MOE_CACHE_PIN_MAX_MIB=5200"
set "LLAMA_MOE_CACHE_PIN_MARGIN_MIB=2048"
set "LLAMA_MOE_CACHE_ADMIT_RATIO=1.2"
set "LLAMA_MOE_CACHE_UNPIN_BOOST=2.0"
set "LLAMA_MOE_CACHE_UNPIN_ADMIT=2.0"
set "LLAMA_MOE_CACHE_UNPIN_CPU_SHARE=0.05"
set "LLAMA_MOE_CACHE_PREFETCH=0"
set "LLAMA_MOE_CACHE_STAGE_MIB=0"
set "LLAMA_MOE_CACHE_MIN_SLOTS=64"
set "LLAMA_KPOOL_RESERVE_NEW=256"

echo ============================================================
echo  Qwen4-35B-A3B GSQ-RCO Optimized (Elastic 256K + Zen4 + sm89)
echo  Web UI: http://127.0.0.1:8080
echo  API:    http://127.0.0.1:8080/v1  (Anthropic /v1/messages)
echo  Model:  Qwen4-35B-A3B-256K (xhigh thinking, zero quality loss)
echo  Press Ctrl+C to stop safely
echo ============================================================
echo.

"%BIN%" -m "%MODEL%" --mmproj "%MMPROJ%" --no-mmproj-offload --alias "Qwen4-35B-A3B-256K" --host 127.0.0.1 --port 8080 -np 1 -ngl 99 -ncmoe 41 --load-mode auto --lazy-mode on --cache-ram 0 --fit off --ctx-checkpoints 6 --moe-cache-mib 3100 --moe-cache-cpu-share 0.5 --backend-sampling -ot "per_layer_token_embd=CPU,token_embd.weight=CPU" -fa on -ctk q4_0 -ctv q4_0 -c 262144 -b 8192 -ub 512 -t 8 -tb 8 -C 0x5555 -Cb 0x5555 --cpu-strict 1 --cpu-strict-batch 1 --prio 2 --prio-batch 2 --poll 100 --poll-batch 100 -md "%DRAFT%" --spec-type draft-dflash2 --spec-draft-sampling probabilistic --spec-draft-n-max 4 --spec-draft-p-min 0.0 --spec-draft-n-ubatch 16 --jinja --reasoning on --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 --no-warmup
pause
