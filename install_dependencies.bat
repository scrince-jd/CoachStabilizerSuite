@echo off
echo ============================================
echo   Installing Coach Stabilizer Suite (Core)
echo ============================================
py -m pip install --upgrade pip
py -m pip install PySide6 opencv-python numpy scipy
echo.
echo Do you want to install NVIDIA CUDA support (PyTorch) + AI Pose (Ultralytics)?
echo (Requires ~2.5 GB download and an NVIDIA GPU)
choice /C YN /M "Press Y to install NVIDIA/AI support or N to skip"
if errorlevel 2 goto done
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
py -m pip install ultralytics
:done
echo.
echo Installation complete. Run: py main.py
pause
