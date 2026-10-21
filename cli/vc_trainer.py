#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练编排：new（新模型）/ add（追加合并重训）/ finetune（微调续训）。

复用 scripts/preprocess.py 的 ffmpeg/切分助手，4 步流程照搬 scripts/train.py：
  预处理(切分+ASR) -> 训练集格式化三连 -> SoVITS 训练 -> GPT 训练
"""

import json
import os
import subprocess
import sys

from vc_config import (GSV_ROOT, SCRIPTS_DIR, PROJECT_ROOT, DOWNLOADS_DIR,
                    LOGS_DIR, SOVITS_W, GPT_W, PRETRAINED, VERSION,
                    S2_JSON, S1_YAML, add_pythonpath)
from vc_models import next_clip_index

sys.path.insert(0, SCRIPTS_DIR)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from preprocess import (find_ffmpeg, find_ffprobe, get_duration,
                        detect_silences, build_segments, extract_clip)


def step(msg):
    print("\n" + "=" * 60)
    print(">>> " + msg)
    print("=" * 60)


def run_subprocess(cmd, cwd=GSV_ROOT, extra_env=None):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    add_pythonpath(env)
    print("  CMD: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=env)
    if r.returncode != 0:
        print(f"[错误] 命令退出码 {r.returncode}: {' '.join(cmd)}")
        sys.exit(r.returncode)


# ---------------------------------------------------------------------------
# 步骤 1：预处理（切分 + ASR），支持多音频 + 追加
# ---------------------------------------------------------------------------
def do_preprocess(audio_files, name, exp_dir, args, append=False):
    step("步骤 1/4：切分 + ASR 转文字")
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    if not ffmpeg:
        print("[错误] 找不到 ffmpeg")
        sys.exit(1)

    inp_wav_dir = os.path.join(exp_dir, "wavs")
    inp_text = os.path.join(exp_dir, "list.txt")
    os.makedirs(inp_wav_dir, exist_ok=True)

    # 追加模式：读取已有列表 + 定位新片段起始序号
    existing_lines = []
    if append and os.path.exists(inp_text):
        with open(inp_text, encoding="utf-8") as f:
            existing_lines = [l for l in f.read().strip("\n").split("\n") if l]
    clip_index = next_clip_index(inp_wav_dir) + 1

    new_clips = []  # (fname, abspath)
    for audio in audio_files:
        total = get_duration(ffprobe, audio)
        print(f"  音频: {audio}  时长 {total:.1f}s")
        silences = detect_silences(ffmpeg, audio, args.noise, args.min_silence)
        segments = build_segments(silences, total, args.min, args.max)
        print(f"  切出 {len(segments)} 段")
        for s, e in segments:
            fname = f"clip_{clip_index:04d}.wav"
            dst = os.path.join(inp_wav_dir, fname)
            if extract_clip(ffmpeg, audio, s, e, dst):
                new_clips.append((fname, dst))
                clip_index += 1

    if not new_clips:
        print("[错误] 没有切出任何片段，请检查音频 / --noise / --min-silence")
        sys.exit(1)

    # ASR（只对新增片段）
    text_map = {}
    if not args.no_asr:
        try:
            from faster_whisper import WhisperModel
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model_path = args.asr_model
            if not os.path.isdir(model_path):
                local = os.path.join(DOWNLOADS_DIR, f"faster-whisper-{args.asr_model}")
                if os.path.isdir(local):
                    model_path = local
            print(f"  加载 ASR 模型 {model_path} (设备 {device}) ...")
            model = WhisperModel(model_path, device=device,
                                 compute_type="float16" if device == "cuda" else "int8")
            for i, (fname, clip) in enumerate(new_clips, 1):
                segs, _ = model.transcribe(
                    clip, language=args.lang, beam_size=5, vad_filter=True,
                    initial_prompt="以下是普通话内容。" if args.lang == "zh" else None,
                )
                text_map[fname] = "".join(s.text for s in segs).strip()
                print(f"  [{i}/{len(new_clips)}] {fname}: {text_map[fname]}")
        except ImportError:
            print("[警告] 未安装 faster-whisper，跳过 ASR（文本留空）")

    # 追加写入列表
    new_lines = [f"{fname}|{name}|{args.lang}|{text_map.get(fname, '')}" for fname, _ in new_clips]
    with open(inp_text, "w", encoding="utf-8") as f:
        f.write("\n".join(existing_lines + new_lines) + "\n")
    print(f"  列表 {inp_text}：已有 {len(existing_lines)} 行 + 新增 {len(new_lines)} 行")


# ---------------------------------------------------------------------------
# 步骤 2：训练集格式化三连
# ---------------------------------------------------------------------------
def do_format(name, exp_dir):
    step("步骤 2/4：训练集格式化三连")
    inp_text = os.path.join(exp_dir, "list.txt")
    inp_wav_dir = os.path.join(exp_dir, "wavs")
    base_env = {
        "inp_text": inp_text,
        "inp_wav_dir": inp_wav_dir,
        "exp_name": name,
        "opt_dir": exp_dir,
        "bert_pretrained_dir": PRETRAINED["bert"],
        "cnhubert_base_dir": PRETRAINED["cnhubert"],
        "sv_path": PRETRAINED["sv"],
        "pretrained_s2G": PRETRAINED["sovits_g"],
        "s2config_path": os.path.join(GSV_ROOT, "GPT_SoVITS", "configs", "s2.json"),
        "version": VERSION,
        "is_half": "True",
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": "0",
    }
    py = sys.executable
    run_subprocess([py, "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"], extra_env=base_env)
    run_subprocess([py, "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"], extra_env=base_env)
    run_subprocess([py, "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"], extra_env=base_env)

    # 合并分片输出
    txt_dst = os.path.join(exp_dir, "2-name2text.txt")
    lines = []
    for part in range(1):
        src = os.path.join(exp_dir, f"2-name2text-{part}.txt")
        if os.path.exists(src):
            with open(src, encoding="utf-8") as f:
                lines += f.read().strip("\n").split("\n")
    with open(txt_dst, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    sem_dst = os.path.join(exp_dir, "6-name2semantic.tsv")
    lines = []
    for part in range(1):
        src = os.path.join(exp_dir, f"6-name2semantic-{part}.tsv")
        if os.path.exists(src):
            with open(src, encoding="utf-8") as f:
                lines += f.read().strip("\n").split("\n")
    with open(sem_dst, "w", encoding="utf-8") as f:
        f.write("item_name\tsemantic_audio\n" + "\n".join(lines) + "\n")

    # 对齐：只保留 text 里存在的片段
    valid = set()
    with open(txt_dst, encoding="utf-8") as f:
        for line in f.read().strip("\n").split("\n"):
            if line:
                valid.add(line.split("\t")[0])
    with open(sem_dst, encoding="utf-8") as f:
        sem_lines = f.read().strip("\n").split("\n")
    sem_lines = [sem_lines[0]] + [l for l in sem_lines[1:] if l.split("\t")[0] in valid]
    with open(sem_dst, "w", encoding="utf-8") as f:
        f.write("\n".join(sem_lines) + "\n")

    required = [txt_dst, sem_dst, os.path.join(exp_dir, "4-cnhubert")]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        print("[错误] 格式化产物缺失: " + ", ".join(missing))
        sys.exit(1)
    print("  格式化完成 ✓")


# ---------------------------------------------------------------------------
# 步骤 3：SoVITS 训练
# ---------------------------------------------------------------------------
def do_train_sovits(name, exp_dir, args, pretrained_g, pretrained_d):
    step("步骤 3/4：SoVITS 训练 (GPU)")
    with open(S2_JSON, encoding="utf-8") as f:
        data = json.load(f)
    data["train"]["batch_size"] = args.batch_size
    data["train"]["epochs"] = args.s2_epochs
    data["train"]["pretrained_s2G"] = pretrained_g
    data["train"]["pretrained_s2D"] = pretrained_d
    data["train"]["if_save_latest"] = True
    data["train"]["if_save_every_weights"] = True
    data["train"]["save_every_epoch"] = 10
    data["train"]["gpu_numbers"] = "0"
    data["train"]["grad_ckpt"] = False
    data["model"]["version"] = VERSION
    data["data"]["exp_dir"] = exp_dir
    data["s2_ckpt_dir"] = exp_dir
    data["save_weight_dir"] = "SoVITS_weights_v2"
    data["name"] = name
    data["version"] = VERSION

    tmp_cfg = os.path.join(GSV_ROOT, "TEMP", "tmp_s2.json")
    os.makedirs(os.path.dirname(tmp_cfg), exist_ok=True)
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    os.makedirs(os.path.join(exp_dir, "logs_s2_v2"), exist_ok=True)
    os.makedirs(SOVITS_W, exist_ok=True)
    run_subprocess([sys.executable, "-s", "GPT_SoVITS/s2_train.py", "--config", tmp_cfg])


# ---------------------------------------------------------------------------
# 步骤 4：GPT 训练
# ---------------------------------------------------------------------------
def do_train_gpt(name, exp_dir, args, pretrained_s1):
    step("步骤 4/4：GPT 训练 (GPU)")
    import yaml
    with open(S1_YAML, encoding="utf-8") as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
    data["train"]["batch_size"] = args.batch_size
    data["train"]["epochs"] = args.gpt_epochs
    data["pretrained_s1"] = pretrained_s1
    data["train"]["save_every_n_epoch"] = 10
    data["train"]["if_save_every_weights"] = True
    data["train"]["if_save_latest"] = True
    data["train"]["if_dpo"] = False
    data["train"]["half_weights_save_dir"] = "GPT_weights_v2"
    data["train"]["exp_name"] = name
    data["train_semantic_path"] = os.path.join(exp_dir, "6-name2semantic.tsv")
    data["train_phoneme_path"] = os.path.join(exp_dir, "2-name2text.txt")
    data["output_dir"] = os.path.join(exp_dir, "logs_s1_v2")

    tmp_cfg = os.path.join(GSV_ROOT, "TEMP", "tmp_s1.yaml")
    os.makedirs(os.path.dirname(tmp_cfg), exist_ok=True)
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

    os.makedirs(os.path.join(exp_dir, "logs_s1_v2"), exist_ok=True)
    os.makedirs(GPT_W, exist_ok=True)
    run_subprocess([sys.executable, "-s", "GPT_SoVITS/s1_train.py", "--config_file", tmp_cfg])


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def train(args):
    for a in args.audio:
        if not os.path.exists(a):
            print(f"[错误] 音频文件不存在: {a}")
            sys.exit(1)

    name = args.name
    exp_dir = os.path.join(LOGS_DIR, name)

    # 决定预训练底座（finetune 用已训练权重）
    pretrained_g = PRETRAINED["sovits_g"]
    pretrained_d = PRETRAINED["sovits_d"]
    pretrained_s1 = PRETRAINED["gpt"]

    if args.mode == "finetune":
        from vc_models import get_model
        m = get_model(name)
        if not m:
            print(f"[错误] 微调模式需要模型 {name} 已存在（在 {SOVITS_W} / {GPT_W} 里找到它）")
            sys.exit(1)
        pretrained_g = m["sovits"]
        pretrained_s1 = m["gpt"]
        print(f"  微调起点：SoVITS={os.path.basename(m['sovits'])}, GPT={os.path.basename(m['gpt'])}")

    append = args.mode in ("add", "finetune")
    if args.mode == "new" and os.path.isdir(exp_dir):
        import shutil
        print(f"[提示] 模型 {name} 已存在训练目录，将清空重建（logs/{name}）")
        shutil.rmtree(exp_dir, ignore_errors=True)

    os.makedirs(exp_dir, exist_ok=True)

    print(f"声音名: {name}  版本: {VERSION}  语言: {args.lang}  模式: {args.mode}")
    print(f"音频: {', '.join(args.audio)}")

    do_preprocess(args.audio, name, exp_dir, args, append=append)
    do_format(name, exp_dir)
    do_train_sovits(name, exp_dir, args, pretrained_g, pretrained_d)
    do_train_gpt(name, exp_dir, args, pretrained_s1)

    print("\n" + "=" * 60)
    print("全部完成！模型产物：")
    print(f"  SoVITS: {SOVITS_W}")
    print(f"  GPT   : {GPT_W}")
    print("用 `vc synth --model %s --input <文档>` 转语音。" % name)
    print("=" * 60)
