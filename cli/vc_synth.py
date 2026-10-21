#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文档转语音：加载模型，分块合成，拼接输出 wav/mp3。"""

import os
import re
import sys

import numpy as np
import soundfile as sf

from vc_config import GSV_ROOT, PROJECT_ROOT, PRETRAINED, TTS_INFER_YAML
from vc_models import pick_reference
from vc_docio import load_document


def _ensure_paths():
    for p in [PROJECT_ROOT, GSV_ROOT, os.path.join(GSV_ROOT, "GPT_SoVITS")]:
        if p not in sys.path:
            sys.path.insert(0, p)


def split_text(text, max_chars=500):
    """按段落/句末标点切成 ≤max_chars 的块，保证句子完整。"""
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chunks = []
    for para in paras:
        while len(para) > max_chars:
            cut = max_chars
            for c in "。！？；.!?;":
                idx = para.rfind(c, 0, max_chars)
                if idx > max_chars // 2:
                    cut = idx + 1
                    break
            chunks.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            chunks.append(para)
    # 合并过小块
    merged = []
    for c in chunks:
        if merged and len(merged[-1]) + len(c) <= max_chars:
            merged[-1] += c
        else:
            merged.append(c)
    return merged


def load_tts(model, device="cuda:0", is_half=True):
    _ensure_paths()
    # GPT-SoVITS 推理内部依赖当前工作目录（sv.py 用 os.getcwd() + 相对 sv_path），
    # 与原 .bat 里 `cd GPT-SoVITS` 一致：切到引擎根目录再加载。
    os.chdir(GSV_ROOT)
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

    cfg = TTS_Config(TTS_INFER_YAML)
    # 关键：全部用绝对路径，避免依赖当前工作目录
    cfg.version = "v2"
    cfg.t2s_weights_path = model["gpt"]
    cfg.vits_weights_path = model["sovits"]
    cfg.bert_base_path = PRETRAINED["bert"]
    cfg.cnhuhbert_base_path = PRETRAINED["cnhubert"]
    cfg.device = device
    cfg.is_half = is_half
    return TTS(cfg)


def _default_inputs(text, ref, prompt_text, lang, speed, top_k=15):
    return {
        "text": text,
        "text_lang": lang,
        "ref_audio_path": ref,
        "prompt_text": prompt_text,
        "prompt_lang": lang,
        "top_k": top_k,
        "top_p": 1,
        "temperature": 1,
        "text_split_method": "cut0",
        "batch_size": 1,
        "speed_factor": speed,
        "seed": -1,
        "parallel_infer": True,
        "repetition_penalty": 1.35,
        "streaming_mode": False,
    }


def synthesize(model, text, output_path, ref=None, prompt_text=None,
               lang="zh", speed=1.0, device="cuda:0", fmt=None):
    """把 text 用 model 合成，写 output_path。返回 (采样率, 秒数)。"""
    if not ref:
        ref, auto_prompt = pick_reference(model["name"])
        if ref is None:
            raise RuntimeError(f"模型 {model['name']} 没有可用参考音频（logs/{model['name']}/wavs 为空或 list.txt 缺文本）")
        if not prompt_text:
            prompt_text = auto_prompt
    if not prompt_text:
        raise RuntimeError("缺少参考音频对应文本：手动指定 --ref 时，请同时用 --prompt-text 提供该音频说了什么；"
                           "不传 --ref 则会自动挑选训练片段并带文本。")

    print(f"加载模型 {model['name']}（epoch {model['epoch']}）...", flush=True)
    tts = load_tts(model, device=device)

    chunks = split_text(text)
    print(f"文本共 {len(text)} 字，切成 {len(chunks)} 块", flush=True)

    sr = None
    parts = []
    for i, chunk in enumerate(chunks, 1):
        inputs = _default_inputs(chunk, ref, prompt_text, lang, speed)
        gen = tts.run(inputs)
        chunk_sr, audio = next(gen)
        if sr is None:
            sr = chunk_sr
        parts.append(np.asarray(audio))
        print(f"  [{i}/{len(chunks)}] {len(chunk)} 字 -> {len(audio)/chunk_sr:.1f}s", flush=True)

    audio = np.concatenate(parts)

    out_dir = os.path.dirname(os.path.abspath(output_path)) or "."
    os.makedirs(out_dir, exist_ok=True)

    ext = fmt or os.path.splitext(output_path)[1].lower().lstrip(".")
    if ext == "mp3":
        import shutil
        tmp_wav = output_path.rsplit(".", 1)[0] + ".__tmp__.wav"
        sf.write(tmp_wav, audio, sr)
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("转 mp3 需要 ffmpeg，请先 conda activate base")
        import subprocess
        r = subprocess.run([ffmpeg, "-y", "-i", tmp_wav, "-codec:a", "libmp3lame", "-b:a", "192k", output_path],
                           capture_output=True, text=True)
        os.remove(tmp_wav)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg 转 mp3 失败: {r.stderr}")
    else:
        if not output_path.lower().endswith(".wav"):
            output_path += ".wav"
        sf.write(output_path, audio, sr)

    return sr, len(audio) / sr
