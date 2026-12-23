@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Programlar OneDrive disinda tutulur (OneDrive'i doldurmasin diye)
set "ORTAM=%LOCALAPPDATA%\AkilliInsanSayim\venv"
if not exist "%ORTAM%\Scripts\python.exe" (
    echo Ilk acilis: gerekli programlar kuruluyor. Bu bir kere olur ve birkac dakika surer...
    python -m venv "%ORTAM%"
    if errorlevel 1 (
        echo Python bulunamadi. python.org adresinden Python kurup tekrar dene.
        pause
        exit /b 1
    )
    "%ORTAM%\Scripts\python.exe" -m pip install --upgrade pip
    "%ORTAM%\Scripts\python.exe" -m pip install ultralytics lap imageio-ffmpeg gradio openvino
)
echo.
echo Arayuz aciliyor... Tarayici kendiliginden acilmazsa: http://127.0.0.1:7860
echo Kapatmak icin bu pencereyi kapat.
"%ORTAM%\Scripts\python.exe" arayuz.py
pause
