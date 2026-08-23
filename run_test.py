#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基础测试框架（唤醒 + 识别）。

入口参数：
  --config      配置文件路径（JSON，可选），加载后放入全局 CONFIG，供 load_model/infer_model 读取
  --data-root   数据集根目录，用于把 test.json 里的相对音频路径拼成绝对路径
  --test-json   测试集描述文件（JSONL，每行一条；也兼容顶层 JSON 数组）
  --model-path  模型路径
  --device      推理设备，如 cpu / cuda / cuda:0
  -o/--output   输出 result.json 路径
  --profile     开启性能统计：推理前后打点计耗时、load_model 后统计内存/显存占用，
                结果 avg_dur(秒) / cpu_mem(MB) / gpu_mem(MB) 写入 result.json。默认关闭。

流程：
  1. 解析参数、加载配置
  2. 读取 test.json → 样本列表
  3. model = load_model(model_path, device)；若 --profile，统计 cpu_mem / gpu_mem
  4. 逐条：把样本中的音频路径解析为绝对路径 → content = infer_model(model, device, sample)
     若 --profile，在 infer_model 前后打点，累加推理耗时
  5. 写出 {"result": {"results": [...], (avg_dur, cpu_mem, gpu_mem 若开启)}}

用户需实现两个接口：load_model 与 infer_model（见下方）。
"""

import os
import sys
import json
import time
import argparse


# ---------- 全局配置 ----------

CONFIG = {}


# ---------- 用户实现接口（预留） ----------

def load_model(model_path, device):
    """加载模型。

    Args:
        model_path: 模型路径（文件或目录）。
        device:     推理设备字符串，如 "cpu" / "cuda:0"。
    Returns:
        模型对象（任意类型），传给 infer_model。
    用户实现本函数。下方为占位实现，直接运行会抛错。
    """
    sys.path.insert(0, os.path.abspath(model_path))
    from official_interface import load_model as frozen_load_model
    return frozen_load_model(model_path, device)


def infer_model(model, device, sample):
    """对单条样本推理，返回识别文本。

    Args:
        model:  load_model 的返回值。
        device: 推理设备字符串。
        sample: test.json 中的一条样本（dict）。其中所有 *.wav 字段的值
                已由框架解析为绝对路径（相对路径基于 --data-root 拼接）。
    Returns:
        识别文本字符串，写入 result.json 的 "content" 字段。
    用户实现本函数。下方为占位实现，直接运行会抛错。
    """
    from official_interface import infer_model as frozen_infer_model
    return frozen_infer_model(model, device, sample)


# ---------- 框架逻辑 ----------

def log(msg):
    print(msg, flush=True)


def _rss_mb():
    """当前进程 RSS，单位 MB。优先用 psutil，缺失则回退到 /proc/self/status。"""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        try:
            with open("/proc/self/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024  # kB → MB
        except Exception:
            pass
        return None


def _gpu_mem_mb(device):
    """指定 device 上的显存占用（MB），非 CUDA 或无 torch 则返回 None。"""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        idx = 0
        if isinstance(device, str) and ":" in device:
            try:
                idx = int(device.split(":", 1)[1])
            except ValueError:
                pass
        return torch.cuda.max_memory_allocated(idx) / (1024 * 1024)
    except Exception:
        return None


def load_config(path):
    """加载 JSON 配置文件到全局 CONFIG。"""
    global CONFIG
    if not path:
        return
    with open(path, encoding="utf-8") as f:
        CONFIG = json.load(f)
    log(f"[*] 已加载配置: {path}（{len(CONFIG)} 个键）")


def load_test_json(path):
    """读取测试集描述文件。

    兼容两种格式：
      - JSONL：每行一个 JSON 对象
      - 顶层 JSON 数组
    """
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return []
    if text[0] == "[":
        return json.loads(text)
    samples = []
    for i, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            samples.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} 第 {i} 行解析失败: {e}")
    return samples


def resolve_audio_paths(sample, data_root):
    """把样本中所有 *.wav 字段的值解析为绝对路径。

    相对路径基于 data_root 拼接；绝对路径保持不变。
    返回样本的浅拷贝，不修改原始 dict。
    """
    out = dict(sample)
    for k, v in sample.items():
        if isinstance(v, str) and v.lower().endswith(".wav"):
            out[k] = v if os.path.isabs(v) else os.path.join(data_root, v)
    return out


def run(args):
    load_config(args.config)
    samples = load_test_json(args.test_json)
    log(f"[*] 读取 {len(samples)} 条样本: {args.test_json}")
    if not samples:
        log("[!] 无样本，退出")
        return

    log(f"[*] 加载模型: {args.model_path}（device={args.device}）")
    model = load_model(args.model_path, args.device)

    profile = args.profile
    cpu_mem = gpu_mem = None
    if profile:
        cpu_mem = _rss_mb()
        gpu_mem = _gpu_mem_mb(args.device)
        log(f"[*] profile: load_model 后 cpu_mem={cpu_mem} MB, gpu_mem={gpu_mem} MB")

    results = []
    total_infer = 0.0
    for i, s in enumerate(samples, 1):
        s_abs = resolve_audio_paths(s, args.data_root)
        t0 = time.perf_counter()
        try:
            content = infer_model(model, args.device, s_abs)
        except Exception as e:
            log(f"[!] 样本 {s.get('id')} 推理失败: {e}")
            content = ""
        total_infer += time.perf_counter() - t0
        if profile:
            cpu_mem = max(cpu_mem or 0.0, _rss_mb() or 0.0)
            gpu_mem = max(gpu_mem or 0.0, _gpu_mem_mb(args.device) or 0.0)
        results.append({"id": s.get("id"), "content": content})
        if i % 100 == 0 or i == len(samples):
            log(f"[*] 进度 {i}/{len(samples)}")

    from official_evaluation_utils import build_official_output
    out_obj = build_official_output(samples, results, total_infer, log)
    if profile:
        avg_dur = total_infer / len(results) if results else 0.0
        out_obj["result"]["avg_dur"] = round(avg_dur, 6)
        out_obj["result"]["cpu_mem"] = round(cpu_mem, 4) if cpu_mem is not None else None
        out_obj["result"]["gpu_mem"] = round(gpu_mem, 4) if gpu_mem is not None else None
        log(f"[*] profile: 推理总耗时 {total_infer:.4f}s, avg_dur={avg_dur:.6f}s")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)
    log(f"[*] 已写出: {args.output}（{len(results)} 条）")


def main():
    ap = argparse.ArgumentParser(description="基础测试框架")
    ap.add_argument("--config", default=None, help="配置文件路径（JSON，可选）")
    ap.add_argument("--data-root", required=True, help="数据集根目录")
    ap.add_argument("--test-json", required=True, help="测试集描述文件路径 (*.json)")
    ap.add_argument("--model-path", required=True, help="模型路径")
    ap.add_argument("--device", default="cpu", help="推理设备，如 cpu / cuda:0")
    ap.add_argument("-o", "--output", default="result.json", help="输出 result.json 路径")
    ap.add_argument("--profile", action="store_true", help="开启推理耗时/内存/显存统计，写入 result.json")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()