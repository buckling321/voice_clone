#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文档文本提取：txt / md / docx。"""

import os
import re


def read_text_file(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def md_to_text(text):
    """把 Markdown 去掉语法，留下可朗读的纯文本。"""
    # 代码块整段去掉
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    # 图片 ![...](...) 去掉
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    # 链接 [文字](url) -> 文字
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    # 表格分隔行 |---| 去掉
    text = re.sub(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", "", text, flags=re.MULTILINE)
    # 标题 # 号去掉
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    # 引用块 > 去掉
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)
    # 列表符号
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.MULTILINE)
    # 加粗/斜体/行内代码
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"_([^_]+)_", r"\1", text)
    text = text.replace("`", "")
    return text


def read_docx_text(path):
    try:
        import docx
    except ImportError:
        raise RuntimeError("解析 .docx 需要 python-docx。请先运行：pip install python-docx")
    d = docx.Document(path)
    paras = [p.text.strip() for p in d.paragraphs if p.text.strip()]
    return "\n".join(paras)


def load_document(path):
    """按扩展名读取文档，返回纯文本字符串。"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".docx":
        return read_docx_text(path)
    text = read_text_file(path)
    if ext == ".md":
        return md_to_text(text)
    return text
