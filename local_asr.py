"""Construct the frozen Paraformer strictly from package-local assets."""

import io
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "assets" / "paraformer"
VENDORED_FUNASR = ROOT / "assets" / "FunASR-v1.4.0"


def load_local_asr(device):
    if not MODEL_DIR.is_dir() or not VENDORED_FUNASR.is_dir():
        raise RuntimeError("package-local ASR assets are missing")
    sys.path.insert(0, str(VENDORED_FUNASR))
    from funasr.auto.auto_model import AutoModel

    with (MODEL_DIR / "config.yaml").open(encoding="utf-8") as stream:
        kwargs = yaml.safe_load(stream)
    kwargs["model_path"] = str(MODEL_DIR)
    kwargs["init_param"] = str(MODEL_DIR / "model.pt")
    kwargs["tokenizer_conf"]["token_list"] = str(MODEL_DIR / "tokens.json")
    kwargs["tokenizer_conf"]["seg_dict"] = str(MODEL_DIR / "seg_dict")
    kwargs["frontend_conf"]["cmvn_file"] = str(MODEL_DIR / "am.mvn")
    kwargs.update({
        "device": str(device),
        "disable_pbar": True,
        "disable_update": True,
        "trust_remote_code": False,
    })

    saved_stdout = sys.stdout
    try:
        sys.stdout = io.StringIO()
        wrapper = AutoModel(**kwargs)
    finally:
        sys.stdout = saved_stdout
    wrapper.model.eval()
    return wrapper
