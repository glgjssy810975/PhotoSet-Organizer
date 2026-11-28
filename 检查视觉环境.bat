@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Project virtual environment not found. Start the app once first.
  pause
  exit /b 1
)
echo === PyTorch and CUDA diagnostics ===
".venv\Scripts\python.exe" -c "import torch; print('PyTorch:', torch.__version__); print('Torch CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected by PyTorch')"
echo.
echo === NVIDIA driver check ===
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo nvidia-smi was not found in PATH.
) else (
  nvidia-smi
)
echo.
pause
