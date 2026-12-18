#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用训练好的模型做一次推理验证，合成一段语音保存为 WAV。"""
import os
import sys
import subprocess

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "GPT_SoVITS"))

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
import soundfile as sf

cfg = TTS_Config("GPT_SoVITS/configs/tts_infer.yaml")
# 关键：正确的属性名是 t2s_weights_path(GPT) / vits_weights_path(SoVITS)
cfg.t2s_weights_path = "GPT_weights_v2/myvoice-e100.ckpt"
cfg.vits_weights_path = "SoVITS_weights_v2/myvoice_e100_s3000.pth"
cfg.device = "cuda:0"
cfg.is_half = True

print("加载训练好的模型 ...")
tts = TTS(cfg)
print("模型加载完成，开始合成 ...")


def pick_ref():
    """选一个 3-10 秒的训练片段作为参考音频。"""
    wav_dir = "logs/myvoice/wavs"
    # 读 list.txt 拿文件名->文本
    text_map = {}
    with open("logs/myvoice/list.txt", encoding="utf-8") as f:
        for line in f.read().strip("\n").split("\n"):
            if line:
                p = line.split("|")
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
print(f"参考音频: {ref}")
print(f"参考文本: {prompt_text}")

inputs = {
    "text": "大家好，欢迎使用声音克隆技术，这是最终测试。",
    "text_lang": "zh",
    "ref_audio_path": ref,
    "prompt_text": prompt_text,
    "prompt_lang": "zh",
    "top_k": 15,
    "top_p": 1,
    "temperature": 1,
    "text_split_method": "cut0",
    "batch_size": 1,
    "speed_factor": 1.0,
    "seed": -1,
    "parallel_infer": True,
    "repetition_penalty": 1.35,
    "streaming_mode": False,
}

gen = tts.run(inputs)
sr, audio = next(gen)

out = "D:/voice_clone/test_output.wav"
sf.write(out, audio, sr)
print(f"合成成功！时长 {len(audio)/sr:.2f}s，采样率 {sr}Hz")
print(f"已保存到: {out}")
