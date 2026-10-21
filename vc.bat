@echo off
rem ============================================================
rem  voice_clone CLI 便捷入口（放在 E:\voice_clone\ 下）
rem  用法： vc list | vc train ... | vc synth ... | vc record ...
rem ============================================================
call "C:\Users\hzjgh\miniconda3\Scripts\activate.bat" GPTSoVits
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
python "%~dp0cli\vc.py" %*
