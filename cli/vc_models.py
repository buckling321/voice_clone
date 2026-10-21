#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型发现 / 配对 / 参考音频挑选。"""

import os
import re
import shutil
import subprocess

from vc_config import SOVITS_W, GPT_W, LOGS_DIR

_SOVITS_RE = re.compile(r"^(?P<name>.+)_e(?P<epoch>\d+)_s\d+\.pth$")
_CLIP_RE = re.compile(r"^clip_(\d+)\.wav$")


def list_models():
    """返回 [{"name","epoch","sovits","gpt"}, ...]，按 name 排序，取每个 name 最高 epoch 的配对。"""
    if not os.path.isdir(SOVITS_W):
        return []
    best = {}
    for fn in os.listdir(SOVITS_W):
        m = _SOVITS_RE.match(fn)
        if not m:
            continue
        name, epoch = m.group("name"), int(m.group("epoch"))
        if name not in best or epoch > best[name][0]:
            best[name] = (epoch, os.path.join(SOVITS_W, fn))
    models = []
    for name in sorted(best):
        epoch, sovits = best[name]
        gpt = os.path.join(GPT_W, f"{name}-e{epoch}.ckpt")
        if os.path.exists(gpt):
            models.append({"name": name, "epoch": epoch, "sovits": sovits, "gpt": gpt})
    return models


def get_model(name):
    for m in list_models():
        if m["name"] == name:
            return m
    return None


def model_names():
    return [m["name"] for m in list_models()]


def _find_ffprobe():
    exe = shutil.which("ffprobe")
    if exe:
        return exe
    fm = shutil.which("ffmpeg")
    if fm:
        return fm.replace("ffmpeg.exe", "ffprobe.exe").replace("ffmpeg", "ffprobe")
    return None


def _read_list_text(name):
    """读 logs/<name>/list.txt，返回 {文件名: 文本}。"""
    list_txt = os.path.join(LOGS_DIR, name, "list.txt")
    text_map = {}
    if os.path.exists(list_txt):
        with open(list_txt, encoding="utf-8") as f:
            for line in f.read().strip("\n").split("\n"):
                if not line:
                    continue
                p = line.split("|")
                if len(p) >= 4:
                    text_map[p[0]] = p[3]
    return text_map


def pick_reference(name, min_s=3.0, max_s=10.0):
    """从 logs/<name>/wavs + list.txt 选一个 3–10s 且有文本的参考片段。

    返回 (ref_wav_path, prompt_text)；找不到返回 (None, None)。
    """
    wav_dir = os.path.join(LOGS_DIR, name, "wavs")
    if not os.path.isdir(wav_dir):
        return None, None
    text_map = _read_list_text(name)
    ffprobe = _find_ffprobe()
    if not ffprobe:
        return None, None

    def duration(p):
        r = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", p],
            capture_output=True, text=True)
        try:
            return float(r.stdout.strip())
        except ValueError:
            return -1.0

    # 第一轮：3–10s 且文本非空
    for fn in sorted(os.listdir(wav_dir)):
        if not text_map.get(fn, "").strip():
            continue
        p = os.path.join(wav_dir, fn)
        d = duration(p)
        if min_s <= d <= max_s:
            return p, text_map[fn].strip()
    # 放宽：只要文本非空
    for fn in sorted(os.listdir(wav_dir)):
        if text_map.get(fn, "").strip():
            return os.path.join(wav_dir, fn), text_map[fn].strip()
    return None, None


def next_clip_index(wav_dir):
    """扫描已有 clip_NNNN.wav，返回下一个可用序号（新片段从它开始）。"""
    mx = 0
    if os.path.isdir(wav_dir):
        for fn in os.listdir(wav_dir):
            m = _CLIP_RE.match(fn)
            if m:
                mx = max(mx, int(m.group(1)))
    return mx
