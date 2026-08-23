"""Offline-only startup guard and immutable asset verification."""

import hashlib
import os
from pathlib import Path
import socket
import urllib.request


ROOT = Path(__file__).resolve().parent
ASSETS = {
    "models/fold3_best.pt": "b1cd052312e04cf2a90dcce2e563009e22e47bb317dfe1f092d0ade451da2fe9",
    "models/paraformer_lora_merged.pt": "6f4b822afad64bf4130593845788dbf1affb89b9ee64c2d475dcb6c1237c9972",
    "configs/wespeaker/config.yaml": "561486e23fa2717edd40342c311fae9e04d8434b67799e87e032541af891ac75",
    "configs/wespeaker/avg_model.pt": "e44852f375b6e22de812f64dc8dad17d2634ed44b90098b5da6c36e0a076cc30",
    "assets/paraformer/config.yaml": "bfd424b9f61846aac63591e96fe24d66b35f4643bddcb4b9bb759db8f987ab79",
    "assets/paraformer/configuration.json": "b7d2917954fc547e43ad61486a5248596738cf5909907eade11e71c56f446f34",
    "assets/paraformer/tokens.json": "2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127",
    "assets/paraformer/seg_dict": "59a2ef803a3f1648ad03a2e1480db1c1ee0c0d7dc4ef4dbd16cea33944329022",
    "assets/paraformer/am.mvn": "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5",
}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_assets():
    errors = []
    for relative, expected in ASSETS.items():
        path = ROOT / relative
        if not path.is_file():
            errors.append(f"missing: {relative}")
            continue
        actual = _sha256(path)
        if actual != expected:
            errors.append(f"hash mismatch: {relative}: {actual} != {expected}")
    vendor_entry = ROOT / "assets" / "FunASR-v1.4.0" / "funasr" / "auto" / "auto_model.py"
    if not vendor_entry.is_file():
        errors.append(f"missing vendored runtime: {vendor_entry.relative_to(ROOT)}")
    local_asr_model = ROOT / "assets" / "paraformer" / "model.pt"
    if not local_asr_model.is_file() or local_asr_model.resolve() != (ROOT / "models" / "paraformer_lora_merged.pt"):
        errors.append("local Paraformer model.pt does not resolve to the frozen merged ASR")
    if errors:
        raise RuntimeError("offline asset verification failed: " + "; ".join(errors))


def block_network():
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    def denied(*args, **kwargs):
        raise RuntimeError("network access prohibited by frozen offline submission")

    socket.create_connection = denied
    socket.socket.connect = denied
    urllib.request.urlopen = denied


def enforce_offline_startup():
    verify_assets()
    block_network()
    print("[*] offline asset verification: PASS", flush=True)
    print("[*] network guard: ENABLED", flush=True)
