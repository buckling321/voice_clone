@echo off
rem ============================================================
rem  GPT-SoVITS WebUI launcher (conda env: GPTSoVits)
rem  双击即可启动，浏览器打开 http://127.0.0.1:9874
rem ============================================================
call "C:\Users\hzjgh\miniconda3\Scripts\activate.bat" GPTSoVits
cd /d "%~dp0GPT-SoVITS"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
python webui.py zh_CN
pause
