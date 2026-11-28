@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Project virtual environment was not found. Run Start.bat once first.
    pause
    exit /b 1
)
echo Installing PyTorch into this project's virtual environment...
echo This is a large download. It does not change or upload your photo files.
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install torch
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import torch; print('PyTorch:',torch.__version__); print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU mode')"
echo.
echo If CUDA available is False, PyTorch may have installed without the NVIDIA CUDA runtime.
echo Use the official selector at https://pytorch.org/get-started/locally/ and choose Windows, Pip, Python, then a CUDA build.
echo After installing, restart the program.
pause
exit /b 0
:failed
echo PyTorch installation failed. Check the error above and network connection.
pause
exit /b 1
