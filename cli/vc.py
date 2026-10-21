#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""voice_clone CLI 主入口。

用法（先 conda activate GPTSoVits）：
  python cli/vc.py list
  python cli/vc.py train --audio 1.m4a [2.m4a ...] [--name 名] [--mode new|add|finetune]
  python cli/vc.py synth --model 名 --input 文档 --output 输出
  python cli/vc.py record [--minutes 20] [--name 标记]
"""

import argparse
import os
import subprocess
import sys

# 让 Windows 控制台始终以 UTF-8 输出中文，避免 GBK 乱码
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

from vc_config import PROJECT_ROOT, SCRIPTS_DIR, SOVITS_W, GPT_W
from vc_models import list_models, get_model, model_names


def cmd_list(args):
    models = list_models()
    if not models:
        print(f"还没有训练好的模型（扫描 {SOVITS_W} / {GPT_W}）")
        return
    print(f"共 {len(models)} 个可用声音模型：\n")
    print(f"{'模型名':<20} {'epoch':>6}  {'SoVITS 权重':<40} {'GPT 权重'}")
    print("-" * 110)
    for m in models:
        print(f"{m['name']:<20} {m['epoch']:>6}  {os.path.basename(m['sovits']):<40} {os.path.basename(m['gpt'])}")


def _prompt_mode():
    print("\n请选择训练模式：")
    print("  [1] new      训练全新声音模型")
    print("  [2] add      给已有音源追加样本，合并后重新训练")
    print("  [3] finetune 从已有模型权重微调续训（快，但可能遗忘旧特征）")
    while True:
        s = input("请输入 1/2/3 或 new/add/finetune：").strip().lower()
        if s in ("1", "new"):
            return "new"
        if s in ("2", "add"):
            return "add"
        if s in ("3", "finetune"):
            return "finetune"
        print("  输入无效，请重新输入。")


def _prompt_name(default=""):
    while True:
        s = input(f"请输入声音模型名（回车确认默认值 '{default}'，可编辑）：").strip()
        if not s:
            s = default
        if not s:
            print("  模型名不能为空。")
            continue
        if any(c in s for c in "\\/:*?\"<>| \t"):
            print("  模型名不能含空格或特殊字符 \\ / : * ? \" < > |")
            continue
        return s


def cmd_train(args):
    # 音频校验
    for a in args.audio:
        if not os.path.exists(a):
            print(f"[错误] 音频文件不存在: {a}")
            sys.exit(1)

    # 交互：确定模式
    if not args.mode:
        models = model_names()
        if models:
            print("当前已有模型：", ", ".join(models))
        args.mode = _prompt_mode()

    # 交互：确定模型名
    if args.mode == "new":
        default = args.name or (os.path.splitext(os.path.basename(args.audio[0]))[0].replace(" ", "_"))
    else:
        # add / finetune 需要选择目标模型
        models = model_names()
        if not models:
            print("[错误] 没有已有模型，无法追加/微调。请先用 new 模式训练。")
            sys.exit(1)
        if not args.name:
            print("\n已有模型：", ", ".join(models))
            while True:
                s = input("请选择要追加/微调的模型名：").strip()
                if s in models:
                    args.name = s
                    break
                print(f"  模型 '{s}' 不存在，可选：{', '.join(models)}")
        default = args.name
    if not args.name:
        args.name = _prompt_name(default)
    # 即使有 --name，new 模式也允许最后再确认一次编辑
    elif args.mode == "new":
        args.name = _prompt_name(args.name)

    print(f"\n将开始训练：模型名={args.name}  模式={args.mode}  音频={', '.join(args.audio)}")

    from vc_trainer import train
    train(args)


def cmd_synth(args):
    if not os.path.exists(args.input):
        print(f"[错误] 输入文档不存在: {args.input}")
        sys.exit(1)

    # 交互：选择模型
    if not args.model:
        models = model_names()
        if not models:
            print("还没有可用模型，请先 `vc train`。")
            sys.exit(1)
        print("\n可用模型：", ", ".join(models))
        while True:
            s = input("请选择要使用的声音模型：").strip()
            if s in models:
                args.model = s
                break
            print(f"  模型 '{s}' 不存在。")
    model = get_model(args.model)
    if not model:
        print(f"[错误] 找不到模型 {args.model}。可用：{', '.join(model_names()) or '（无）'}")
        sys.exit(1)

    from vc_docio import load_document
    text = load_document(args.input)
    if not text.strip():
        print("[错误] 文档内容为空")
        sys.exit(1)

    output = args.output or (os.path.splitext(args.input)[0] + ".wav")

    from vc_synth import synthesize
    sr, dur = synthesize(model, text, output, ref=args.ref,
                         prompt_text=args.prompt_text,
                         lang=args.lang, speed=args.speed, fmt=args.format)
    print(f"\n合成完成！{dur:.1f}s，采样率 {sr}Hz")
    print(f"已保存到: {output}")


def cmd_record(args):
    py = sys.executable
    cmd = [py, os.path.join(SCRIPTS_DIR, "record.py")]
    if args.minutes is not None:
        cmd += ["--minutes", str(args.minutes)]
    if args.name:
        cmd += ["--name", args.name]
    print("  CMD: " + " ".join(cmd))
    r = subprocess.run(cmd)
    sys.exit(r.returncode)


def build_parser():
    p = argparse.ArgumentParser(prog="vc", description="GPT-SoVITS 声音克隆 CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("list", help="列出已训练的声音模型")
    sp.set_defaults(func=cmd_list)

    tp = sub.add_parser("train", help="训练声音模型（新模型/追加重训/微调）")
    tp.add_argument("--audio", nargs="+", required=True, help="一个或多个录音样本路径")
    tp.add_argument("--name", default="", help="模型名（不填则交互输入，可编辑）")
    tp.add_argument("--mode", choices=["new", "add", "finetune"], default="",
                    help="训练模式：new 新模型 / add 追加合并重训 / finetune 微调续训（不填则交互选择）")
    tp.add_argument("--lang", default="zh", help="语言（默认 zh）")
    tp.add_argument("--asr-model", default="small", help="ASR 模型 small/medium/large-v3")
    tp.add_argument("--no-asr", action="store_true", help="跳过 ASR")
    tp.add_argument("--min", type=float, default=3.0)
    tp.add_argument("--max", type=float, default=10.0)
    tp.add_argument("--noise", type=float, default=-35.0)
    tp.add_argument("--min-silence", type=float, default=0.4)
    tp.add_argument("--batch-size", type=int, default=6)
    tp.add_argument("--s2-epochs", type=int, default=100)
    tp.add_argument("--gpt-epochs", type=int, default=100)
    tp.set_defaults(func=cmd_train)

    xp = sub.add_parser("synth", help="文档转语音")
    xp.add_argument("--model", default="", help="声音模型名（不填则交互选择）")
    xp.add_argument("--input", required=True, help="输入文档 txt/md/docx")
    xp.add_argument("--output", default="", help="输出音频路径（默认同文档名 .wav）")
    xp.add_argument("--ref", default="", help="参考音频路径（默认自动挑选）")
    xp.add_argument("--prompt-text", default="", help="参考音频对应的文字（手动指定 --ref 时需一起提供）")
    xp.add_argument("--lang", default="zh", help="语言（默认 zh）")
    xp.add_argument("--speed", type=float, default=1.0, help="语速（默认 1.0）")
    xp.add_argument("--format", choices=["wav", "mp3"], default="wav", help="输出格式（默认 wav）")
    xp.set_defaults(func=cmd_synth)

    rp = sub.add_parser("record", help="录音样本")
    rp.add_argument("--minutes", type=float, default=None, help="录音分钟数（默认 20）")
    rp.add_argument("--name", default="", help="文件名标记")
    rp.set_defaults(func=cmd_record)

    return p


def main():
    # 让子进程/导入能定位 GPT_SoVITS 包与 scripts
    for path in [SCRIPTS_DIR, PROJECT_ROOT, os.path.join(PROJECT_ROOT, "GPT-SoVITS")]:
        if path not in sys.path:
            sys.path.insert(0, path)
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
