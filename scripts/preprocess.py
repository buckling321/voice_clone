#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练前预处理脚本 —— GPT-SoVITS 声音克隆用
========================================================
把 data/raw_audio/ 下的原始录音处理成训练集：

  1. 归一化：统一转成 WAV / 单声道 / 16kHz / 16bit
  2. 静音切分：按静音把长音频切成 3–10 秒的句子片段
  3. ASR 标注：用 faster-whisper 为每个片段生成文本（可选，--no-asr 跳过）
  4. 生成 text.list：每行「音频路径|说话人|语言|文本」

用法（需激活 GPTSoVits 环境）：
  conda activate GPTSoVits
  python scripts/preprocess.py                    # 完整流程
  python scripts/preprocess.py --no-asr           # 只做归一化+切分，不跑 ASR
  python scripts/preprocess.py --lang zh          # 指定语言（默认自动检测）
  python scripts/preprocess.py --min 3 --max 10   # 指定片段时长范围
  python scripts/preprocess.py --asr-model medium # 换更大的 ASR 模型（更准更慢）

产出：
  data/processed/audio/*.wav   切割后的片段
  data/processed/text.list     音频路径 + 文本标注
"""

import argparse
import os
import shutil
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw_audio")
PROC_AUDIO_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "audio")
TEXT_LIST = os.path.join(PROJECT_ROOT, "data", "processed", "text.list")

# 使用国内 HF 镜像下载 faster-whisper 模型
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    for c in [
        os.path.expanduser("~/miniconda3/Library/bin/ffmpeg.exe"),
        r"C:\Users\hzjgh\miniconda3\Library\bin\ffmpeg.exe",
    ]:
        if os.path.exists(c):
            return c
    return None


def find_ffprobe():
    exe = shutil.which("ffprobe")
    if exe:
        return exe
    return find_ffmpeg().replace("ffmpeg.exe", "ffprobe.exe") if find_ffmpeg() else None


def get_duration(ffprobe, path):
    cmd = [ffprobe, "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def normalize(ffmpeg, src, dst):
    """转成 16kHz 单声道 16bit，必要时加峰值归一化。"""
    cmd = [ffmpeg, "-y", "-i", src, "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", dst]
    r = run(cmd)
    return r.returncode == 0


def detect_silences(ffmpeg, path, noise_db, min_silence):
    """返回 [(start, end), ...] 静音区间列表（单位秒）。"""
    cmd = [ffmpeg, "-i", path, "-af",
           f"silencedetect=noise={noise_db}dB:d={min_silence}", "-f", "null", "-"]
    r = run(cmd)
    silences = []
    start = None
    for line in r.stderr.splitlines():
        if "silence_start" in line:
            try:
                start = float(line.split("silence_start:")[1].strip().split()[0])
            except (ValueError, IndexError):
                start = None
        elif "silence_end" in line and start is not None:
            try:
                end = float(line.split("silence_end:")[1].strip().split()[0])
                silences.append((start, end))
            except (ValueError, IndexError):
                pass
            start = None
    return silences


def build_segments(silences, total_dur, min_clip, max_clip, pad=0.1):
    """由静音区间反推语音片段，并切到 [min_clip, max_clip] 范围。"""
    speech = []
    cursor = 0.0
    for s_start, s_end in silences:
        if s_start - cursor >= 0.4:  # 有效语音段
            speech.append((cursor, s_start))
        cursor = max(cursor, s_end)
    if total_dur - cursor >= 0.4:
        speech.append((cursor, total_dur))

    segments = []
    for a, b in speech:
        dur = b - a
        if dur < 0.5:  # 太短，视为噪声跳过
            continue
        # 分段：超过 max_clip 的切块
        pos = a
        while pos < b - 1e-6:
            chunk_end = min(pos + max_clip, b)
            # 最后一块若太短则并到上一块
            if b - chunk_end < min_clip and chunk_end != pos + max_clip:
                chunk_end = b
            s = max(0.0, pos - pad)
            e = min(total_dur, chunk_end + pad)
            if e - s >= 0.5:
                segments.append((s, e))
            pos = chunk_end
    return segments


def extract_clip(ffmpeg, src, start, end, dst):
    cmd = [ffmpeg, "-y", "-i", src, "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
           "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", dst]
    return run(cmd).returncode == 0


def run_asr(clips, model_name, lang, device):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("[错误] 未安装 faster-whisper。请先：pip install faster-whisper")
        return None

    print(f"加载 ASR 模型 {model_name} ...")
    model_path = model_name
    if not os.path.isdir(model_path):
        local = os.path.join(PROJECT_ROOT, "downloads", f"faster-whisper-{model_name}")
        if os.path.isdir(local):
            model_path = local
    model = WhisperModel(model_path, device=device, compute_type="float16" if device == "cuda" else "int8")
    results = {}
    for i, clip in enumerate(clips, 1):
        segments, info = model.transcribe(
            clip, language=lang, beam_size=5,
            vad_filter=True, initial_prompt="以下是普通话内容。" if lang == "zh" else None,
        )
        text = "".join(s.text for s in segments).strip()
        results[clip] = text
        print(f"  [{i}/{len(clips)}] {os.path.basename(clip)} -> {text}")
    return results


def main():
    p = argparse.ArgumentParser(description="GPT-SoVITS 训练前预处理")
    p.add_argument("--min", type=float, default=3.0, help="片段最短秒数（默认 3）")
    p.add_argument("--max", type=float, default=10.0, help="片段最长秒数（默认 10）")
    p.add_argument("--noise", type=float, default=-35.0, help="静音判定阈值 dB（默认 -35）")
    p.add_argument("--min-silence", type=float, default=0.4, help="静音最短时长秒（默认 0.4）")
    p.add_argument("--no-asr", action="store_true", help="跳过 ASR 文本标注")
    p.add_argument("--asr-model", default="small", help="faster-whisper 模型名（small/medium/large-v3）")
    p.add_argument("--lang", default=None, help="语言（zh/en/ja...，默认自动检测）")
    p.add_argument("--speaker", default="default", help="说话人名称（写入 text.list）")
    args = p.parse_args()

    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    if not ffmpeg:
        print("[错误] 找不到 ffmpeg。请先激活 conda base 环境。")
        sys.exit(1)

    os.makedirs(PROC_AUDIO_DIR, exist_ok=True)

    raw_files = sorted(
        f for f in os.listdir(RAW_DIR)
        if f.lower().endswith((".wav", ".mp3", ".m4a", ".flac"))
    )
    if not raw_files:
        print(f"[错误] data/raw_audio/ 下没有音频文件。请先运行录音脚本：python scripts/record.py")
        sys.exit(1)

    print(f"发现 {len(raw_files)} 个原始音频文件\n")

    clips = []  # 所有切分后的片段绝对路径
    for rf in raw_files:
        src = os.path.join(RAW_DIR, rf)
        print(f"处理 {rf} ...")
        total = get_duration(ffprobe, src)
        print(f"  时长 {total:.1f}s")

        silences = detect_silences(ffmpeg, src, args.noise, args.min_silence)
        segments = build_segments(silences, total, args.min, args.max)
        print(f"  切出 {len(segments)} 段")

        base = os.path.splitext(rf)[0]
        for idx, (s, e) in enumerate(segments, 1):
            dst = os.path.join(PROC_AUDIO_DIR, f"{base}_{idx:03d}.wav")
            if extract_clip(ffmpeg, src, s, e, dst):
                clips.append(dst)
    print(f"\n共切出 {len(clips)} 个片段 -> {PROC_AUDIO_DIR}")

    # ASR
    text_map = {}
    if not args.no_asr and clips:
        device = "cuda"
        try:
            import torch
            if not torch.cuda.is_available():
                device = "cpu"
        except Exception:
            device = "cpu"
        print(f"\n运行 ASR（设备：{device}）...")
        text_map = run_asr(clips, args.asr_model, args.lang, device) or {}

    # 写 text.list
    lines = []
    for clip in clips:
        text = text_map.get(clip, "")
        lines.append(f"{clip}|{args.speaker}|{args.lang or 'auto'}|{text}")
    with open(TEXT_LIST, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[OK] 已生成 {TEXT_LIST}（{len(lines)} 行）")
    print("\n下一步：把 audio 目录和 text.list 导入 GPT-SoVITS WebUI 进行「训练集格式化一键三连」，然后开始训练。")


if __name__ == "__main__":
    main()
