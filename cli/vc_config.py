#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""路径配置：以本文件位置自动定位项目根，不硬编码盘符（迁移后天然可用）。"""

import os

CLI_DIR = os.path.dirname(os.path.abspath(__file__))      # .../cli
PROJECT_ROOT = os.path.dirname(CLI_DIR)                   # 项目根（E:\voice_clone）
GSV_ROOT = os.path.join(PROJECT_ROOT, "GPT-SoVITS")       # GPT-SoVITS 源码根
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DOWNLOADS_DIR = os.path.join(PROJECT_ROOT, "downloads")

LOGS_DIR = os.path.join(GSV_ROOT, "logs")
SOVITS_W = os.path.join(GSV_ROOT, "SoVITS_weights_v2")
GPT_W = os.path.join(GSV_ROOT, "GPT_weights_v2")

VERSION = "v2"
CONDA_ENV = "GPTSoVits"

# 预训练底座（new / add 模式使用；finetune 模式用已训练权重覆盖）
_PM = os.path.join(GSV_ROOT, "GPT_SoVITS", "pretrained_models")
_BASE = os.path.join(_PM, "gsv-v2final-pretrained")
PRETRAINED = {
    "sovits_g": os.path.join(_BASE, "s2G2333k.pth"),
    "sovits_d": os.path.join(_BASE, "s2D2333k.pth"),
    "gpt": os.path.join(_BASE, "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"),
    "bert": os.path.join(_PM, "chinese-roberta-wwm-ext-large"),
    "cnhubert": os.path.join(_PM, "chinese-hubert-base"),
    "sv": os.path.join(_PM, "sv", "pretrained_eres2netv2w24s4ep4.ckpt"),
}

TTS_INFER_YAML = os.path.join(GSV_ROOT, "GPT_SoVITS", "configs", "tts_infer.yaml")
S2_JSON = os.path.join(GSV_ROOT, "GPT_SoVITS", "configs", "s2.json")
S1_YAML = os.path.join(GSV_ROOT, "GPT_SoVITS", "configs", "s1longer-v2.yaml")


def add_pythonpath(env):
    """让子进程能 import GPT_SoVITS 包（prepare_datasets 等脚本在子目录）。"""
    pp = env.get("PYTHONPATH", "")
    needed = [GSV_ROOT, os.path.join(GSV_ROOT, "GPT_SoVITS"), os.path.join(GSV_ROOT, "tools")]
    existing = set(pp.split(os.pathsep)) if pp else set()
    paths = [p for p in needed if p and p not in existing]
    env["PYTHONPATH"] = os.pathsep.join(paths + ([pp] if pp else []))
    return env
