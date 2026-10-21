#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
声音采集脚本 —— GPT-SoVITS 声音克隆用
========================================================
输出格式严格满足要求：WAV / 单声道 / 16kHz / 16bit

用法：
  python record.py --list                    # 列出所有麦克风设备
  python record.py                           # 录音 20 分钟（高质量目标），Ctrl+C 可提前停
  python record.py --minutes 15              # 录音 15 分钟
  python record.py --minutes 10 --name 基础版 # 指定时长 + 文件名标记
  python record.py --device "麦克风阵列 (Realtek(R) Audio)"   # 指定设备
  python record.py --out 我的声音.wav         # 指定完整输出路径

录音技巧（README 要求）：
  * 麦克风距嘴 15–20cm，避免喷麦
  * 环境安静，无背景音乐、无回声（信噪比 ≥30dB）
  * 用自然语速朗读，句子之间停顿 0.5–1 秒（便于后续切分）
  * 朗读内容要覆盖目标音色常见发音：日常口语、数字、中英文混读等
"""

import argparse
import datetime
import os
import shutil
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RAW_AUDIO_DIR = os.path.join(PROJECT_ROOT, "data", "raw_audio")

# 物理麦克风（实测识别到的真实输入设备），其余 Nahimic/网易 均为虚拟设备，勿用
DEFAULT_DEVICE = "麦克风阵列 (Realtek(R) Audio)"


def find_ffmpeg():
    """定位 ffmpeg，优先系统 PATH，其次 conda base。"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    # 尝试常见 conda base 路径
    candidates = [
        os.path.expanduser("~/miniconda3/Library/bin/ffmpeg.exe"),
        os.path.expanduser("~/anaconda3/Library/bin/ffmpeg.exe"),
        r"C:\Users\hzjgh\miniconda3\Library\bin\ffmpeg.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def list_devices(ffmpeg):
    print("正在枚举音频输入设备 ...\n")
    cmd = [ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    # 设备列表打印在 stderr
    print(r.stderr)


def record(ffmpeg, device, out_path, minutes):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "dshow", "-i", f"audio={device}",
        "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
    ]
    if minutes:
        cmd += ["-t", str(int(minutes * 60))]
    cmd.append(out_path)

    print(f"设备   : {device}")
    print(f"输出   : {out_path}")
    print(f"格式   : WAV / 单声道 / 16kHz / 16bit")
    if minutes:
        print(f"时长   : {minutes} 分钟（自动停止）")
    else:
        print(f"时长   : 不限（Ctrl+C 停止）")
    print("\n[开始录音] 请开始朗读。Ctrl+C 停止。\n")

    t0 = time.time()
    proc = subprocess.Popen(cmd)

    try:
        while proc.poll() is None:
            elapsed = int(time.time() - t0)
            mm, ss = divmod(elapsed, 60)
            if minutes:
                total = int(minutes * 60)
                print(f"\r已录 {mm:02d}:{ss:02d} / {minutes} 分钟 ({100 * elapsed // total}%)",
                      end="", flush=True)
            else:
                print(f"\r已录 {mm:02d}:{ss:02d}", end="", flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        # Ctrl+C：ffmpeg 同进程组也会收到信号并正常收尾写 WAV 头
        print("\n\n正在停止并保存 ...")
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    rc = proc.returncode
    print()
    if rc == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        size_mb = os.path.getsize(out_path) / 1024 / 1024
        dur = int(time.time() - t0)
        print(f"[OK] 录音完成：{out_path}")
        print(f"   文件大小 {size_mb:.1f} MB，约 {dur} 秒")
        print("\n下一步：运行预处理脚本切分并生成文本标注：")
        print("  python scripts/preprocess.py")
    else:
        print(f"[错误] 录音失败（ffmpeg 返回码 {rc}）。请确认设备名正确：python record.py --list")


def main():
    p = argparse.ArgumentParser(description="GPT-SoVITS 声音采集")
    p.add_argument("--list", action="store_true", help="列出麦克风设备")
    p.add_argument("--device", default=DEFAULT_DEVICE, help=f"输入设备名（默认：{DEFAULT_DEVICE}）")
    p.add_argument("--minutes", type=float, default=20.0, help="录音时长（分钟，默认 20）")
    p.add_argument("--name", default="", help="文件名标记（追加到时间戳后）")
    p.add_argument("--out", default="", help="完整输出路径（覆盖默认命名）")
    args = p.parse_args()

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        print("[错误] 找不到 ffmpeg。请先激活 conda base 环境（ffmpeg 已装在 base 里）。")
        sys.exit(1)

    if args.list:
        list_devices(ffmpeg)
        return

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.name}" if args.name else ""
    out_path = args.out if args.out else os.path.join(RAW_AUDIO_DIR, f"rec_{ts}{tag}.wav")

    record(ffmpeg, args.device, out_path, args.minutes)


if __name__ == "__main__":
    main()
