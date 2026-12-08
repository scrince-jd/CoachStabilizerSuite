@echo off
echo ============================================
echo   Instalando Coach Stabilizer Suite (Base)
echo ============================================
py -m pip install --upgrade pip
py -m pip install PySide6 opencv-python numpy scipy
echo.
echo ¿Deseas instalar soporte NVIDIA CUDA (PyTorch) + IA Pose (Ultralytics)?
echo (Requiere ~2.5 GB de descarga y tarjeta NVIDIA)
choice /C SN /M "Presiona S para instalar NVIDIA/IA o N para omitir"
if errorlevel 2 goto fin
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
py -m pip install ultralytics
:fin
echo.
echo Instalacion terminada. Ejecuta: py main.py
pause
