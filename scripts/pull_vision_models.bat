@echo off
REM ==============================================================================
REM EKIP - Local Vision Model Pull Utility for Ollama
REM ==============================================================================
echo ====================================================================
echo  EKIP Multimodal RAG - Local Vision Model Downloader
echo ====================================================================
echo.
echo Recommended setup for RTX 4050 6GB VRAM:
echo   Primary:  qwen2.5-vl:3b  (~3.2 GB VRAM, state-of-the-art vision)
echo   Fallback: moondream      (~1.7 GB RAM, lightweight for CPU)
echo.

where ollama >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] 'ollama' is not installed or not in your system PATH.
    echo Please install Ollama from https://ollama.com and run this script again.
    pause
    exit /b 1
)

echo Pulling recommended vision model: qwen2.5-vl:3b ...
ollama pull qwen2.5-vl:3b

echo.
set /p PULL_FALLBACK="Do you also want to pull lightweight fallback model (moondream)? (y/N): "
if /i "%PULL_FALLBACK%"=="y" (
    echo Pulling moondream fallback model...
    ollama pull moondream
)

echo.
echo ====================================================================
echo  Setup Complete!
echo  To use local vision in EKIP, configure .env:
echo    VISION_ENGINE=LOCAL
echo    VISION_MODEL=qwen2.5-vl:3b
echo ====================================================================
pause
