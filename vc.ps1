# ============================================================
#  voice_clone CLI 入口（PowerShell 版）
#  用法： .\vc.ps1 list
#        .\vc.ps1 train --audio 录音.m4a --name 我的声音 --mode new
#        .\vc.ps1 synth --model 我的声音 --input 文章.txt
#  （首次运行若被执行策略拦截，见 使用指南.md 的 PowerShell 章节）
# ============================================================
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CondaRoot = "C:\Users\hzjgh\miniconda3"
$Python     = Join-Path $CondaRoot "envs\GPTSoVits\python.exe"

if (-not (Test-Path $Python)) {
    Write-Error "找不到 GPTSoVits 环境的 Python：$Python"
    exit 1
}

# 编码与国内镜像（与 vc.bat 一致）
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8       = "1"
$env:HF_ENDPOINT      = "https://hf-mirror.com"

# 把 conda base 的 ffmpeg 等工具加进 PATH（等价于 activate base 的效果）
$env:PATH = "$CondaRoot\Library\bin;$CondaRoot\Scripts;$CondaRoot;$env:PATH"

& $Python (Join-Path $ScriptDir "cli\vc.py") @args
exit $LASTEXITCODE
