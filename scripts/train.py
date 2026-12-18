#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPT-SoVITS 一键训练脚本（GPU / v2 版本）
========================================================
把一段录音（m4a/wav/mp3）训练成声音模型，全自动跑完：
  预处理(切分+ASR) -> 训练集格式化三连 -> SoVITS训练 -> GPT训练

用法（先激活环境）：
  conda activate GPTSoVits
  cd /d/voice_clone
  python scripts/train.py --audio "E:/voice_clone/9月29日 2(1).m4a"

常用参数：
  --name 声音名          实验名（默认取文件名）
  --lang zh              语言（默认 zh）
  --asr-model small      ASR 模型：small / medium / large-v3（越大越准越慢）
  --batch-size 6         训练批次（8GB 显存建议 4-6）
  --s2-epochs 100        SoVITS 训练轮数
  --gpt-epochs 100       GPT 训练轮数
  --steps preprocess,format,sovits,gpt   只跑指定步骤（逗号分隔）

产物：
  GPT-SoVITS/SoVITS_weights_v2/<name>_e*.pth   SoVITS 模型
  GPT-SoVITS/GPT_weights_v2/<name>-e*.ckpt     GPT 模型
"""

import argparse
import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
GSV_ROOT = os.path.join(PROJECT_ROOT, "GPT-SoVITS")  # GPT-SoVITS 源码根目录

sys.path.insert(0, SCRIPT_DIR)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 复用 preprocess.py 里的音频处理函数
from preprocess import (
    find_ffmpeg, find_ffprobe, get_duration, detect_silences,
    build_segments, extract_clip,
)

VERSION = "v2"
PRETRAINED = {
    "sovits_g": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
    "sovits_d": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2D2333k.pth",
    "gpt": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
    "bert": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
    "cnhubert": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
    "sv": "GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt",
}


def step(msg):
    print("\n" + "=" * 60)
    print(">>> " + msg)
    print("=" * 60)


def run_subprocess(cmd, cwd=GSV_ROOT, extra_env=None):
    """在 GPT-SoVITS 根目录下运行子进程，继承当前 python 环境。"""
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    # 强制 UTF-8 输出，避免 GBK 控制台打印 emoji/符号时报 UnicodeEncodeError
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    # 让子进程能 import GPT_SoVITS 包内的 text/module/AR 等模块
    # （prepare_datasets/*.py 在子目录，默认 sys.path 不含 GPT_SoVITS/）
    pp = os.environ.get("PYTHONPATH", "")
    needed = [GSV_ROOT, os.path.join(GSV_ROOT, "GPT_SoVITS"), os.path.join(GSV_ROOT, "tools")]
    existing = set(pp.split(os.pathsep)) if pp else set()
    paths = [p for p in needed if p not in existing and p]
    env["PYTHONPATH"] = os.pathsep.join(paths + ([pp] if pp else []))
    print("  CMD: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=env)
    if r.returncode != 0:
        print(f"[错误] 命令退出码 {r.returncode}: {' '.join(cmd)}")
        sys.exit(r.returncode)


# ---------------------------------------------------------------------------
# 步骤 1：预处理（切分 + ASR）
# ---------------------------------------------------------------------------
def do_preprocess(args, exp_dir, inp_wav_dir, inp_text):
    step("步骤 1/4：切分 + ASR 转文字")
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    if not ffmpeg:
        print("[错误] 找不到 ffmpeg")
        sys.exit(1)

    os.makedirs(inp_wav_dir, exist_ok=True)

    total = get_duration(ffprobe, args.audio)
    print(f"  音频时长: {total:.1f} 秒 ({total / 60:.1f} 分钟)")

    silences = detect_silences(ffmpeg, args.audio, args.noise, args.min_silence)
    segments = build_segments(silences, total, args.min, args.max)
    print(f"  切出 {len(segments)} 段")

    clips = []  # (filename, absolute_path)
    for idx, (s, e) in enumerate(segments, 1):
        fname = f"clip_{idx:04d}.wav"
        dst = os.path.join(inp_wav_dir, fname)
        if extract_clip(ffmpeg, args.audio, s, e, dst):
            clips.append((fname, dst))

    if not clips:
        print("[错误] 没有切出任何片段，请检查 --noise / --min-silence 参数")
        sys.exit(1)

    # ASR
    text_map = {}
    if not args.no_asr:
        try:
            from faster_whisper import WhisperModel
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model_path = args.asr_model
            # 优先使用本地已下载的模型（hf-mirror 的 Xet 重定向会卡 huggingface_hub）
            if not os.path.isdir(model_path):
                local = os.path.join(PROJECT_ROOT, "downloads", f"faster-whisper-{args.asr_model}")
                if os.path.isdir(local):
                    model_path = local
            print(f"  加载 ASR 模型 {model_path} (设备 {device}) ...")
            model = WhisperModel(model_path, device=device,
                                 compute_type="float16" if device == "cuda" else "int8")
            for i, (fname, clip) in enumerate(clips, 1):
                segs, _ = model.transcribe(
                    clip, language=args.lang, beam_size=5, vad_filter=True,
                    initial_prompt="以下是普通话内容。" if args.lang == "zh" else None,
                )
                text_map[fname] = "".join(s.text for s in segs).strip()
                print(f"  [{i}/{len(clips)}] {fname}: {text_map[fname]}")
        except ImportError:
            print("[警告] 未安装 faster-whisper，跳过 ASR（文本留空，需后续手动补）")

    # 写列表：文件名|说话人|语言|文本
    with open(inp_text, "w", encoding="utf-8") as f:
        for fname, _ in clips:
            f.write(f"{fname}|{args.name}|{args.lang}|{text_map.get(fname, '')}\n")
    print(f"  已生成列表: {inp_text} ({len(clips)} 行)")


# ---------------------------------------------------------------------------
# 步骤 2：训练集格式化三连
# ---------------------------------------------------------------------------
def do_format(args, exp_dir, inp_text, inp_wav_dir):
    step("步骤 2/4：训练集格式化三连")
    base_env = {
        "inp_text": inp_text,
        "inp_wav_dir": inp_wav_dir,
        "exp_name": args.name,
        "opt_dir": exp_dir,
        "bert_pretrained_dir": PRETRAINED["bert"],
        "cnhubert_base_dir": PRETRAINED["cnhubert"],
        "sv_path": PRETRAINED["sv"],
        "pretrained_s2G": PRETRAINED["sovits_g"],
        "s2config_path": "GPT_SoVITS/configs/s2.json",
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

    # 合并分片输出（单 GPU 时 i_part=0）：
    #   2-name2text-0.txt   -> 2-name2text.txt   （无表头）
    #   6-name2semantic-0.tsv -> 6-name2semantic.tsv（加表头 item_name\tsemantic_audio）
    txt_dst = os.path.join(exp_dir, "2-name2text.txt")
    if not os.path.exists(txt_dst):
        lines = []
        for part in range(1):
            src = os.path.join(exp_dir, f"2-name2text-{part}.txt")
            if os.path.exists(src):
                with open(src, "r", encoding="utf-8") as f:
                    lines += f.read().strip("\n").split("\n")
        with open(txt_dst, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    sem_dst = os.path.join(exp_dir, "6-name2semantic.tsv")
    if not os.path.exists(sem_dst):
        lines = []
        for part in range(1):
            src = os.path.join(exp_dir, f"6-name2semantic-{part}.tsv")
            if os.path.exists(src):
                with open(src, "r", encoding="utf-8") as f:
                    lines += f.read().strip("\n").split("\n")
        with open(sem_dst, "w", encoding="utf-8") as f:
            f.write("item_name\tsemantic_audio\n" + "\n".join(lines) + "\n")

    # 对齐：只保留 2-name2text.txt 里存在的片段（剔除空文本/清洗失败的片段）
    valid = set()
    with open(txt_dst, "r", encoding="utf-8") as f:
        for line in f.read().strip("\n").split("\n"):
            if line:
                valid.add(line.split("\t")[0])
    with open(sem_dst, "r", encoding="utf-8") as f:
        sem_lines = f.read().strip("\n").split("\n")
    sem_lines = [sem_lines[0]] + [l for l in sem_lines[1:] if l.split("\t")[0] in valid]
    with open(sem_dst, "w", encoding="utf-8") as f:
        f.write("\n".join(sem_lines) + "\n")

    # 校验产物
    required = [
        os.path.join(exp_dir, "2-name2text.txt"),
        os.path.join(exp_dir, "6-name2semantic.tsv"),
        os.path.join(exp_dir, "4-cnhubert"),
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        print("[错误] 格式化产物缺失: " + ", ".join(missing))
        sys.exit(1)
    print("  格式化完成 ✓")


# ---------------------------------------------------------------------------
# 步骤 3：SoVITS 训练
# ---------------------------------------------------------------------------
def do_train_sovits(args, exp_dir):
    step("步骤 3/4：SoVITS 训练 (GPU)")
    cfg_path = os.path.join(GSV_ROOT, "GPT_SoVITS", "configs", "s2.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    data["train"]["batch_size"] = args.batch_size
    data["train"]["epochs"] = args.s2_epochs
    data["train"]["pretrained_s2G"] = PRETRAINED["sovits_g"]
    data["train"]["pretrained_s2D"] = PRETRAINED["sovits_d"]
    data["train"]["if_save_latest"] = True
    data["train"]["if_save_every_weights"] = True
    data["train"]["save_every_epoch"] = 10
    data["train"]["gpu_numbers"] = "0"
    data["train"]["grad_ckpt"] = False
    data["model"]["version"] = VERSION
    data["data"]["exp_dir"] = exp_dir
    data["s2_ckpt_dir"] = exp_dir
    data["save_weight_dir"] = "SoVITS_weights_v2"
    data["name"] = args.name
    data["version"] = VERSION

    tmp_cfg = os.path.join(GSV_ROOT, "TEMP", "tmp_s2.json")
    os.makedirs(os.path.dirname(tmp_cfg), exist_ok=True)
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    # 保存目录必须预先存在（save_checkpoint / savee 不会自动创建）
    os.makedirs(os.path.join(exp_dir, "logs_s2_v2"), exist_ok=True)
    os.makedirs(os.path.join(GSV_ROOT, "SoVITS_weights_v2"), exist_ok=True)

    run_subprocess([sys.executable, "-s", "GPT_SoVITS/s2_train.py", "--config", tmp_cfg])


# ---------------------------------------------------------------------------
# 步骤 4：GPT 训练
# ---------------------------------------------------------------------------
def do_train_gpt(args, exp_dir):
    step("步骤 4/4：GPT 训练 (GPU)")
    import yaml
    cfg_path = os.path.join(GSV_ROOT, "GPT_SoVITS", "configs", "s1longer-v2.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=yaml.FullLoader)

    data["train"]["batch_size"] = args.batch_size
    data["train"]["epochs"] = args.gpt_epochs
    data["pretrained_s1"] = PRETRAINED["gpt"]
    data["train"]["save_every_n_epoch"] = 10
    data["train"]["if_save_every_weights"] = True
    data["train"]["if_save_latest"] = True
    data["train"]["if_dpo"] = False
    data["train"]["half_weights_save_dir"] = "GPT_weights_v2"
    data["train"]["exp_name"] = args.name
    data["train_semantic_path"] = os.path.join(exp_dir, "6-name2semantic.tsv")
    data["train_phoneme_path"] = os.path.join(exp_dir, "2-name2text.txt")
    data["output_dir"] = os.path.join(exp_dir, "logs_s1_v2")

    tmp_cfg = os.path.join(GSV_ROOT, "TEMP", "tmp_s1.yaml")
    os.makedirs(os.path.dirname(tmp_cfg), exist_ok=True)
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

    # 保存目录必须预先存在
    os.makedirs(os.path.join(exp_dir, "logs_s1_v2"), exist_ok=True)
    os.makedirs(os.path.join(GSV_ROOT, "GPT_weights_v2"), exist_ok=True)

    run_subprocess([sys.executable, "-s", "GPT_SoVITS/s1_train.py", "--config_file", tmp_cfg])


def main():
    p = argparse.ArgumentParser(description="GPT-SoVITS 一键训练")
    p.add_argument("--audio", required=True, help="输入录音路径 (m4a/wav/mp3)")
    p.add_argument("--name", default="", help="声音名/实验名（默认取文件名）")
    p.add_argument("--lang", default="zh", help="语言（默认 zh）")
    p.add_argument("--asr-model", default="small", help="ASR 模型")
    p.add_argument("--no-asr", action="store_true", help="跳过 ASR")
    p.add_argument("--min", type=float, default=3.0)
    p.add_argument("--max", type=float, default=10.0)
    p.add_argument("--noise", type=float, default=-35.0)
    p.add_argument("--min-silence", type=float, default=0.4)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--s2-epochs", type=int, default=100)
    p.add_argument("--gpt-epochs", type=int, default=100)
    p.add_argument("--steps", default="preprocess,format,sovits,gpt",
                   help="逗号分隔：preprocess,format,sovits,gpt")
    args = p.parse_args()

    if not os.path.exists(args.audio):
        print(f"[错误] 音频文件不存在: {args.audio}")
        sys.exit(1)
    if not args.name:
        args.name = os.path.splitext(os.path.basename(args.audio))[0].replace(" ", "_")

    exp_dir = os.path.join(GSV_ROOT, "logs", args.name)
    inp_wav_dir = os.path.join(exp_dir, "wavs")
    inp_text = os.path.join(exp_dir, "list.txt")
    os.makedirs(exp_dir, exist_ok=True)

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    print(f"声音名: {args.name}  版本: {VERSION}  语言: {args.lang}")
    print(f"步骤: {steps}")

    if "preprocess" in steps:
        do_preprocess(args, exp_dir, inp_wav_dir, inp_text)
    if "format" in steps:
        do_format(args, exp_dir, inp_text, inp_wav_dir)
    if "sovits" in steps:
        do_train_sovits(args, exp_dir)
    if "gpt" in steps:
        do_train_gpt(args, exp_dir)

    print("\n" + "=" * 60)
    print("全部完成！模型产物：")
    print("  SoVITS: GPT-SoVITS/SoVITS_weights_v2/")
    print("  GPT   : GPT-SoVITS/GPT_weights_v2/")
    print("可在 WebUI 的推理页面选择这两个模型合成语音。")
    print("=" * 60)


if __name__ == "__main__":
    main()
