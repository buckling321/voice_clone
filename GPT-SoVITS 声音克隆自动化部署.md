GPT-SoVITS 声音克隆自动化部署 README
本 README 面向自动化 Agent，提供从零到可用的完整操作指令。
所有命令均可直接复制执行，请按顺序完成各步骤。

====================================================================
一、环境要求
====================================================================

项目 最低要求 推荐配置
操作系统 Windows 10+ / Ubuntu 20.04+ Windows 11 / Ubuntu 22.04
/ macOS 14+
Python 3.9 – 3.10（numba 要求 <3.11） 3.10
GPU NVIDIA 显卡，CUDA 11.8+，显存≥4GB RTX 3060 12GB 或以上
内存 16GB 32GB
存储 50GB 可用空间 100GB SSD

已验证的环境组合：

Python 版本 PyTorch 版本 CUDA 版本
3.9 2.0.1 11.8
3.10.13 2.1.2 12.3
3.10.17 2.5.1 12.4
3.11 2.7.0 12.8
3.9 2.2.2 CPU

RTX 50 系显卡特别提醒：
Blackwell 架构需要 CUDA 12.8 及以上 + PyTorch 2.7.0 及以上，
否则会因架构不匹配而报错。

====================================================================
二、安装步骤
====================================================================

2.1 Windows 用户（推荐整合包，解压即用）

步骤 1：下载整合包（约 8.7GB）

wget https://huggingface.co/lj1995/GPT-SoVITS-windows-package/resolve/main/GPT-SoVITS-v3lora-20250228.7z?download=true -O GPT-SoVITS-windows.7z

中国地区用户可使用镜像下载地址（见官方文档中的语雀链接）。

步骤 2：解压并启动

7z x GPT-SoVITS-windows.7z -o./GPT-SoVITS
cd GPT-SoVITS
go-webui.bat

解压后双击 go-webui.bat 即可启动 WebUI。

2.2 Linux 用户（Conda 环境）

创建并激活虚拟环境
conda create -n GPTSoVits python=3.10 -y
conda activate GPTSoVits

安装（根据显卡选择 device 和 source）
bash install.sh --device CU128 --source HF --download-uvr5

参数说明：
--device：CU126（CUDA 12.6）/ CU128（CUDA 12.8）/ ROCM / CPU
--source：HF（HuggingFace）/ HF-Mirror（中国镜像）/ ModelScope
--download-uvr5：可选，下载人声分离工具

2.3 macOS 用户

注意：Mac 上使用 GPU 训练的模型效果显著低于其他设备，
因此 GPT-SoVITS 在 Mac 上默认使用 CPU 训练。

安装 Xcode 命令行工具
xcode-select --install

安装 FFmpeg
brew install ffmpeg

安装项目
conda create -n GPTSoVits python=3.10 -y
conda activate GPTSoVits
bash install.sh --device MPS --source HF

2.4 Windows 手动安装（非整合包）

conda create -n GPTSoVits python=3.10 -y
conda activate GPTSoVits
pwsh -F install.ps1 --Device CU128 --Source HF-Mirror --DownloadUVR5

额外依赖：下载 ffmpeg.exe 和 ffprobe.exe 放置到 GPT-SoVITS 根目录下
（Windows 用户需要）。同时安装 Visual Studio 2017 运行库（仅韩语 TTS 需要）。

2.5 预训练模型下载

整合包通常已包含预训练模型。如果手动安装，需要下载以下模型文件
并放入对应目录：

GPT-SoVITS/
└── GPT_SoVITS/
└── pretrained_models/
├── s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt # BERT 模型
├── s2G488k.pth # SoVITS 生成器
├── s2D488k.pth # SoVITS 判别器
├── chinese-hubert-base/ # HuBERT 中文模型
├── chinese-roberta-wwm-ext-large/ # RoBERTa 中文模型
└── gsv-v4-pretrained/ # GPT 模型（v4）

模型下载来源：
HuggingFace 官方仓库 lj1995/GPT-SoVITS 或 ModelScope 镜像。

2.6 验证安装

conda activate GPTSoVits
python -c "import torch; print('PyTorch:', torch.version); print('CUDA available:', torch.cuda.is_available())"

若输出 PyTorch 版本且 CUDA available: True，则安装成功。

====================================================================
三、准备训练数据
====================================================================

3.1 录音要求

项目 要求
音频格式 WAV，单声道，16kHz 或 24kHz 采样率，16bit 精度
单段时长 3–10 秒（完整句子）
总时长 5–10 分钟（基础克隆），10–20 分钟（高质量）
信噪比 ≥30dB，无背景音乐、无回声
麦克风距离 15–20cm，防止喷麦

3.2 数据预处理（在 WebUI 中完成）

启动 WebUI 后，依次执行以下步骤：

步骤 1：人声分离（可选）
如果录音含背景音乐，使用集成 UVR5 工具分离出纯人声。

步骤 2：音频切割
将长音频按句子切成 3–10 秒片段。

步骤 3：语音降噪
对含噪片段进行降噪处理。

步骤 4：语音转文字（ASR）
使用 WebUI 的自动语音识别功能，为每个音频片段生成对应文本标注。

步骤 5：训练集格式化一键三连
点击“开启训练集格式化一键三连”，系统自动完成文本分词、
SSL 特征提取和语义 token 生成。

预处理后的数据格式：

data/
├── raw_audio/ # 原始录音
└── processed/
├── audio/ # 切割后的音频片段
└── text.list # 音频路径 + 对应文本

====================================================================
四、训练声音模型
====================================================================

4.1 训练参数

参数 推荐值 说明
batch_size 4–8 6GB 显存设 4–6，12GB 可设 8–16
学习率 1e-4 语音任务通常需要较低学习率
总训练轮数 100–200 5–10 分钟数据推荐 100 epochs

4.2 训练命令（WebUI 中操作）

在 WebUI 训练页面依次点击：

开启 SoVITS 训练

开启 GPT 训练

训练时间参考（10 分钟数据）：

硬件 预计训练时间
RTX 3060 0.5–1 小时
RTX 5070 15–30 分钟
纯 CPU 12–21 小时

4.3 训练产物

训练完成后，模型文件保存在：
GPT_SoVITS/SoVITS_weights/ 和 GPT_SoVITS/GPT_weights/ 目录下，
单个声音模型大小约 50–200MB。

====================================================================
五、推理与 API 调用
====================================================================

5.1 启动 API 服务

conda activate GPTSoVits
cd GPT-SoVITS
python api_v2.py -a 127.0.0.1 -p 9880 -c GPT_SoVITS/configs/tts_infer.yaml

参数说明：
-a：绑定地址，默认 127.0.0.1
-p：绑定端口，默认 9880
-c：TTS 配置文件路径

5.2 GET 请求合成语音

http://127.0.0.1:9880/tts?text=你好世界&text_lang=zh&ref_audio_path=archive_jingyuan_1.wav&prompt_lang=zh&prompt_text=参考音频对应的文本&text_split_method=cut5&batch_size=1&media_type=wav&streaming_mode=true

5.3 POST 请求合成语音

{
"text": "需要合成的文本",
"text_lang": "zh",
"ref_audio_path": "参考音频文件路径",
"prompt_text": "参考音频对应的文本",
"prompt_lang": "zh",
"top_k": 15,
"top_p": 1,
"temperature": 1,
"text_split_method": "cut5",
"batch_size": 1,
"speed_factor": 1.0,
"streaming_mode": true,
"seed": -1,
"parallel_infer": true,
"repetition_penalty": 1.35
}

关键参数说明：

参数 类型 说明
text str 待合成文本（必填）
text_lang str 文本语言：zh / en / ja / ko / yue
ref_audio_path str 参考音频路径（必填）
prompt_text str 参考音频对应的文本
speed_factor float 语速控制，1.0 为正常
streaming_mode bool/int 0=关闭，1=最佳质量，2=中等，3=最快
temperature float 情感温度，越高越有表现力

响应：成功返回 WAV 音频流（HTTP 200）；失败返回错误 JSON（HTTP 400）。

5.4 模型切换

切换 GPT 模型
http://127.0.0.1:9880/set_gpt_weights?weights_path=GPT_SoVITS/GPT_weights/your_model.ckpt

切换 SoVITS 模型
http://127.0.0.1:9880/set_sovits_weights?weights_path=GPT_SoVITS/SoVITS_weights/your_model.pth

====================================================================
六、常见问题与排错
====================================================================

问题 解决方案
CUDA 版本不匹配 通过 nvidia-smi 确认驱动版本，选择对应 PyTorch 版本
FFmpeg 缺失 Windows 下载 ffmpeg.exe 和 ffprobe.exe 放到根目录；
Linux 用 conda install ffmpeg
内存不足 减小 batch_size，或启用梯度检查点
RTX 50 系报错 确保 CUDA ≥12.8 + PyTorch ≥2.7.0
路径含中文导致报错 解压到纯英文路径下
训练效果差 优先检查音频质量（降噪、文本对齐），
而非增加训练轮数

====================================================================
七、完整流程总览
====================================================================

安装（整合包 / Conda）
↓
下载预训练模型 → 放入 pretrained_models/
↓
录制 5–10 分钟干净录音
↓
WebUI 预处理（人声分离 → 切割 → 降噪 → ASR 标注 → 格式化一键三连）
↓
WebUI 训练（SoVITS 训练 + GPT 训练，15–60 分钟）
↓
启动 API 服务 → 通过 HTTP 请求合成语音

====================================================================
八、参考链接
====================================================================

官方 GitHub 仓库：
https://github.com/RVC-Boss/GPT-SoVITS

整合包下载（HuggingFace）：
https://huggingface.co/lj1995/GPT-SoVITS-windows-package

用户手册（简体中文）：
https://www.yuque.com/baicaigongchang1145haoyuangong/ib3g1e

云端体验（AutoDL）：
https://www.codewithgpu.com/i/RVC-Boss/GPT-SoVITS/GPT-SoVITS-Official

预训练模型（HuggingFace）：
https://huggingface.co/lj1995/GPT-SoVITS

====================================================================
文件结束
====================================================================