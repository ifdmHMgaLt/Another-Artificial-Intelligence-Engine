@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title AAIE chat - ru chat model (d512 L8)

rem Defaults: be90 checkpoint (be series, tap_gate + BOS/EOS, val 2.9474, ~46M tokens).
rem Override with AAIE_CKPT / AAIE_VOCAB in the environment.
set "CKPT=data\chatdata\run\be90\be90.ckpt"
set "VOCAB=data\chatdata\run\be90\be90.ckpt.vocab"
if defined AAIE_CKPT set "CKPT=%AAIE_CKPT%"
if defined AAIE_VOCAB set "VOCAB=%AAIE_VOCAB%"
set "DMODEL=512"
set "LAYERS=8"
set "DFF=2048"

if not defined HIP_PATH if exist "D:\tpas\AMD\ROCm" set "HIP_PATH=D:\tpas\AMD\ROCm"

if not exist "target-cpu\release\aaie.exe" (
    echo ERROR: target-cpu\release\aaie.exe not found.
    echo Build it first: cargo build --release --features hip --bin aaie
    pause
    exit /b 1
)
if not exist "%CKPT%" (
    echo ERROR: %CKPT% not found.
    pause
    exit /b 1
)
if not exist "%VOCAB%" (
    echo ERROR: %VOCAB% not found.
    pause
    exit /b 1
)

if "%~1"=="" (
    "target-cpu\release\aaie.exe" chat --checkpoint %CKPT% --vocab-file %VOCAB% --d-model %DMODEL% --n-layers %LAYERS% --d-ff %DFF% --mixer conv --device gpu --temperature 0.4 --rep-penalty 1.2 --new 120 --context 2048
) else (
    "target-cpu\release\aaie.exe" chat --checkpoint %CKPT% --vocab-file %VOCAB% --d-model %DMODEL% --n-layers %LAYERS% --d-ff %DFF% --mixer conv --device gpu %*
)

if errorlevel 1 (
    echo.
    echo Chat exited with an error. Press any key to close.
    pause >nul
)
endlocal
