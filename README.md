# voice_clone CLI

基于 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 的声音克隆命令行工具，覆盖「录音样本训练声音模型」→「文档转语音」全流程。

## 功能

- `vc train` —— 训练声音模型（支持 `new` 新模型 / `add` 追加合并重训 / `finetune` 微调续训），训练前可交互编辑模型名
- `vc synth` —— 文档转语音（支持 `.txt` / `.md` / `.docx`），可自主选择声音模型
- `vc list` —— 列出已训练模型
- `vc record` —— 录音样本

## 目录结构

```
voice_clone-cli\
├── cli\                  # CLI 源码（入口 vc.py）
├── scripts\              # 底层依赖（preprocess.py / record.py）
├── vc.bat / vc.ps1       # CMD / PowerShell 便捷入口
├── 使用指南.md            # 完整使用指南
└── README.md
```

## 依赖（需自行准备，不在本仓库内）

本仓库只包含 CLI 代码。运行前需在本项目根目录放置 GPT-SoVITS 引擎：

```
voice_clone-cli\
└── GPT-SoVITS\           # clone https://github.com/RVC-Boss/GPT-SoVITS 并准备预训练模型
```

- GPT-SoVITS 源码与预训练模型请参照官方文档准备（`pretrained_models`、`chinese-roberta-wwm-ext-large`、`chinese-hubert-base` 等）
- conda 环境需安装 `torch`、`faster-whisper`、`soundfile`、`numpy`、`pyyaml`；处理 `.docx` 额外装 `python-docx`
- CLI 会自动定位自身所在目录，`GPT-SoVITS\` 放对位置即可用

## 快速开始

```bash
conda activate GPTSoVits
cd voice_clone-cli

python cli/vc.py list
python cli/vc.py train --audio 录音.m4a --name 我的声音 --mode new
python cli/vc.py synth --model 我的声音 --input 文章.txt --output 输出.wav
```

Windows 下也可用 `vc.bat`（CMD）或 `vc.ps1`（PowerShell）代替 `python cli/vc.py`。

详见 [使用指南.md](./使用指南.md)。
