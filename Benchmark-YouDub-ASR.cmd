@echo off
setlocal
cd /d "%~dp0"
set "YOUDUB_BENCHMARK_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%YOUDUB_BENCHMARK_PYTHON%" set "YOUDUB_BENCHMARK_PYTHON=python"
if "%~1"=="" goto choose
"%YOUDUB_BENCHMARK_PYTHON%" -B -X utf8 "%~dp0scripts\asr_benchmark.py" %*
exit /b %errorlevel%
:choose
"%YOUDUB_BENCHMARK_PYTHON%" -B -X utf8 "%~dp0scripts\asr_benchmark.py" --choose --open
pause
