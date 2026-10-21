@echo off
rem ============================================================
rem  GPT-SoVITS API server launcher (conda env: GPTSoVits)
rem  启动后 API 地址: http://127.0.0.1:9880
rem ============================================================
call "C:\Users\hzjgh\miniconda3\Scripts\activate.bat" GPTSoVits
cd /d "%~dp0GPT-SoVITS"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
python api_v2.py -a 127.0.0.1 -p 9880 -c GPT_SoVITS/configs/tts_infer.yaml
pause
