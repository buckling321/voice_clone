#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用训练好的 myvoice 模型，把训练录音的文字稿转成约 2 分钟样例音频。"""
import os
import sys
import subprocess

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "GPT_SoVITS"))

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
import soundfile as sf

cfg = TTS_Config("GPT_SoVITS/configs/tts_infer.yaml")
cfg.t2s_weights_path = "GPT_weights_v2/myvoice-e100.ckpt"   # GPT 模型
cfg.vits_weights_path = "SoVITS_weights_v2/myvoice_e100_s3000.pth"  # SoVITS 模型
cfg.device = "cuda:0"
cfg.is_half = True

print("加载训练好的模型 ...", flush=True)
tts = TTS(cfg)
print("模型加载完成", flush=True)


def pick_ref():
    """选一个 3-10 秒、有文本的训练片段作为参考音频。"""
    wav_dir = "logs/myvoice/wavs"
    text_map = {}
    with open("logs/myvoice/list.txt", encoding="utf-8") as f:
        for line in f.read().strip("\n").split("\n"):
            if not line:
                continue
            p = line.split("|")
            if len(p) >= 4:
                text_map[p[0]] = p[3]
    for fn in sorted(os.listdir(wav_dir)):
        p = os.path.join(wav_dir, fn)
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", p],
            capture_output=True, text=True)
        try:
            dur = float(r.stdout.strip())
        except ValueError:
            continue
        if 3.0 <= dur <= 10.0 and text_map.get(fn, "").strip():
            return p, text_map[fn]
    return None, None


ref, prompt_text = pick_ref()
print(f"参考音频: {ref}", flush=True)
print(f"参考文本: {prompt_text}", flush=True)

# 拼接文字稿，取约 550 字（中文语速约 4 字/秒 → 约 2 分钟）
segs = []
with open("logs/myvoice/list.txt", encoding="utf-8") as f:
    for line in f.read().strip("\n").split("\n"):
        if not line:
            continue
        p = line.split("|")
        if len(p) >= 4 and p[3].strip():
            segs.append(p[3].strip())

full_text = "".join(segs)
TARGET_CHARS = 550
sample_text = full_text[:TARGET_CHARS]
# 回退到最近的句号/逗号，保证句子完整
for cut in range(len(sample_text) - 1, 0, -1):
    if sample_text[cut] in "。！？；":
        sample_text = sample_text[:cut + 1]
        break

print(f"合成文本共 {len(sample_text)} 字:", flush=True)
print(sample_text, flush=True)

inputs = {
    "text": sample_text,
    "text_lang": "zh",
    "ref_audio_path": ref,
    "prompt_text": prompt_text,
    "prompt_lang": "zh",
    "top_k": 15,
    "top_p": 1,
    "temperature": 1,
    "text_split_method": "cut5",
    "batch_size": 1,
    "speed_factor": 1.0,
    "seed": -1,
    "parallel_infer": True,
    "repetition_penalty": 1.35,
    "streaming_mode": False,
}

print("开始合成 ...", flush=True)
gen = tts.run(inputs)
sr, audio = next(gen)

out = "D:/voice_clone/sample_2min.wav"
sf.write(out, audio, sr)
dur = len(audio) / sr
print(f"合成成功！时长 {dur:.1f}s（{dur/60:.2f} 分钟），采样率 {sr}Hz", flush=True)
print(f"已保存到: {out}", flush=True)
