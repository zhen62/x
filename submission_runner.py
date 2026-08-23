#!/usr/bin/env python3
"""Frozen B34 hidden-test inference runner.

Input JSONL records contain only:
  {"id": "...", "enrollment_audio": "...", "command_audio": "..."}

Audio paths are absolute or relative to the input JSONL directory. Output JSONL
contains only ``id`` and ``final_hypothesis``. Model paths and decision constants
are intentionally not configurable from the command line.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


ROOT = Path(__file__).resolve().parent
SV_CHECKPOINT = ROOT / "models" / "fold3_best.pt"
SV_SHA256 = "b1cd052312e04cf2a90dcce2e563009e22e47bb317dfe1f092d0ade451da2fe9"
ASR_CHECKPOINT = ROOT / "models" / "paraformer_lora_merged.pt"
ASR_SHA256 = "6f4b822afad64bf4130593845788dbf1affb89b9ee64c2d475dcb6c1237c9972"
PRIMARY_THRESHOLD = 0.42300000000000004
B29_CUTOFF = 0.021
SAMPLE_RATE = 16_000
MODEL_NAME = str(ROOT / "assets" / "paraformer")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_artifacts() -> None:
    expected = ((SV_CHECKPOINT, SV_SHA256), (ASR_CHECKPOINT, ASR_SHA256))
    for path, expected_hash in expected:
        if not path.is_file():
            raise RuntimeError(f"Frozen artifact is missing: {path}")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Frozen artifact hash mismatch: {path}; "
                f"expected={expected_hash}, actual={actual_hash}"
            )


class FrozenSV(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        output = self.backbone(features)
        output = output[-1] if isinstance(output, tuple) else output
        return F.normalize(output, p=2, dim=1)


def load_audio(path: Path) -> torch.Tensor:
    waveform, sample_rate = torchaudio.load(str(path))
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform.squeeze(0).to(torch.float32)


def frozen_fbank(waveform: torch.Tensor) -> torch.Tensor:
    from wespeaker.cli.speaker import kaldi

    features = kaldi.fbank(
        waveform.unsqueeze(0),
        num_mel_bins=80,
        frame_length=25,
        frame_shift=10,
        sample_frequency=SAMPLE_RATE,
    )
    return features - features.mean(dim=0)


def load_sv(device: torch.device) -> FrozenSV:
    import wespeaker

    handle = wespeaker.load_model(str(ROOT / "configs" / "wespeaker"))
    handle.apply_vad = False
    model = FrozenSV(handle.model).to(device)
    checkpoint = torch.load(SV_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    del checkpoint, handle
    return model


def load_asr(device: torch.device) -> Any:
    local_funasr = ROOT / "assets" / "FunASR-v1.4.0"
    sys.path.insert(0, str(local_funasr))
    from funasr.auto.auto_model import AutoModel

    saved_stdout = sys.stdout
    try:
        sys.stdout = io.StringIO()
        wrapper = AutoModel(
            model=MODEL_NAME,
            device=str(device),
            disable_pbar=True,
            disable_update=True,
        )
    finally:
        sys.stdout = saved_stdout

    checkpoint = torch.load(ASR_CHECKPOINT, map_location="cpu", weights_only=True)
    wrapper.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    wrapper.model.eval()
    del checkpoint
    return wrapper


def decode_asr(wrapper: Any, command_waveform: torch.Tensor) -> str:
    result = wrapper.generate(input=command_waveform.cpu().numpy().astype(np.float32))
    if not result:
        return ""
    text = str(result[0].get("text", ""))
    if " " in text and text.replace(" ", ""):
        tokens = text.split()
        if all(len(token) == 1 for token in tokens[:5]):
            text = "".join(tokens)
    return text


class FrozenSubmissionPipeline:
    def __init__(self, device: str):
        self.device = torch.device(device)
        self.sv = load_sv(self.device)
        self.asr = load_asr(self.device)
        gc.collect()

    def infer(self, enrollment_path: Path, command_path: Path) -> str:
        enrollment_waveform = load_audio(enrollment_path)
        command_waveform = load_audio(command_path)
        enrollment_features = frozen_fbank(enrollment_waveform).unsqueeze(0).to(self.device)
        command_features = frozen_fbank(command_waveform).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            enrollment_embedding = self.sv(enrollment_features)
            command_embedding = self.sv(command_features)
            score = float(
                F.cosine_similarity(enrollment_embedding, command_embedding, dim=1).item()
            )
            if score < PRIMARY_THRESHOLD:
                return ""

            pair_abs = torch.abs(enrollment_embedding * command_embedding)
            concentration = float((pair_abs.max() / pair_abs.sum()).item())
            if concentration < B29_CUTOFF:
                return ""

        return decode_asr(self.asr, command_waveform)


def resolve_audio_path(value: Any, base_dir: Path, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty path string")
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    return path


def validate_record(record: Any, line_number: int) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError(f"Input line {line_number} must be a JSON object")
    required = {"id", "enrollment_audio", "command_audio"}
    if set(record) != required:
        raise ValueError(
            f"Input line {line_number} must contain exactly {sorted(required)}; "
            f"received {sorted(record)}"
        )
    if not isinstance(record["id"], (str, int)):
        raise ValueError(f"Input line {line_number} id must be a string or integer")
    return record


def run_manifest(input_jsonl: Path, output_jsonl: Path, device: str) -> None:
    verify_frozen_artifacts()
    pipeline = FrozenSubmissionPipeline(device)
    base_dir = input_jsonl.resolve().parent

    with input_jsonl.open("r", encoding="utf-8") as source, output_jsonl.open(
        "w", encoding="utf-8"
    ) as destination:
        for line_number, raw_line in enumerate(source, start=1):
            if not raw_line.strip():
                continue
            record = validate_record(json.loads(raw_line), line_number)
            enrollment_path = resolve_audio_path(
                record["enrollment_audio"], base_dir, "enrollment_audio"
            )
            command_path = resolve_audio_path(
                record["command_audio"], base_dir, "command_audio"
            )
            hypothesis = pipeline.infer(enrollment_path, command_path)
            destination.write(
                json.dumps(
                    {"id": record["id"], "final_hypothesis": hypothesis},
                    ensure_ascii=False,
                )
                + "\n"
            )
            destination.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frozen B34 hidden-test runner")
    parser.add_argument("--input-jsonl", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify frozen artifact hashes without loading models",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verify_frozen_artifacts()
    if args.verify_only:
        print("Frozen artifact verification: PASS")
        return
    if not args.input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL does not exist: {args.input_jsonl}")
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    run_manifest(args.input_jsonl, args.output_jsonl, args.device)


if __name__ == "__main__":
    main()
