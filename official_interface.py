"""Frozen XH-202615 implementation for the official load_model/infer_model hooks."""

from pathlib import Path
import sys
import time


def _log(message):
    print(message, flush=True)


def load_model(model_path, device):
    from offline_runtime import enforce_offline_startup
    enforce_offline_startup()
    package_root = Path(model_path).resolve()
    if package_root.is_file():
        package_root = package_root.parent
    if not (package_root / "submission_runner.py").is_file():
        raise FileNotFoundError(f"submission runner not found: {package_root / 'submission_runner.py'}")
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))

    import torch
    import submission_runner as frozen
    from local_asr import load_local_asr

    if frozen.ROOT.resolve() != package_root:
        raise RuntimeError(
            f"submission package mismatch: requested={package_root}, loaded={frozen.ROOT.resolve()}"
        )
    frozen.verify_frozen_artifacts()
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")

    _log(f"[*] SV model path: {frozen.SV_CHECKPOINT}")
    _log(f"[*] SV SHA256: {frozen.sha256_file(frozen.SV_CHECKPOINT)}")
    _log(f"[*] ASR model path: {frozen.ASR_CHECKPOINT}")
    _log(f"[*] ASR SHA256: {frozen.sha256_file(frozen.ASR_CHECKPOINT)}")
    _log(f"[*] device: {device_obj}")
    _log(f"[*] CUDA runtime: {torch.version.cuda}")
    _log("[*] inference mode: torch.inference_mode; batch=1; fixed fold3")
    return {
        "frozen": frozen,
        "device": device_obj,
        "sv": frozen.load_sv(device_obj),
        "asr": load_local_asr(device_obj),
        "timing": {"sv": 0.0, "b29": 0.0, "asr": 0.0},
    }


def _audio_fields(sample):
    official = ("唤醒音频名字", "识别音频名字")
    legacy = ("唤醒音频", "识别音频")
    if all(key in sample for key in official):
        return official
    if all(key in sample for key in legacy):
        _log(f"[!] 非官方字段 schema: {sorted(sample.keys())}")
        _log(f"[!] 显式兼容映射: {legacy[0]}->{official[0]}, {legacy[1]}->{official[1]}")
        return legacy
    _log(f"[!] 不支持的 sample schema: {sorted(sample.keys())}")
    raise KeyError(f"required audio fields are {official}; received schema={sorted(sample.keys())}")


def _sync(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def infer_model(model, device, sample):
    import torch
    import torch.nn.functional as F

    frozen = model["frozen"]
    if str(torch.device(device)) != str(model["device"]):
        raise RuntimeError(f"device changed after load_model: {device} != {model['device']}")
    wake_key, command_key = _audio_fields(sample)
    enrollment_waveform = frozen.load_audio(Path(sample[wake_key]))
    command_waveform = frozen.load_audio(Path(sample[command_key]))
    enrollment_features = frozen.frozen_fbank(enrollment_waveform).unsqueeze(0).to(model["device"])
    command_features = frozen.frozen_fbank(command_waveform).unsqueeze(0).to(model["device"])

    _sync(torch, model["device"])
    start = time.perf_counter()
    with torch.inference_mode():
        enrollment_embedding = model["sv"](enrollment_features)
        command_embedding = model["sv"](command_features)
        score = float(F.cosine_similarity(
            enrollment_embedding, command_embedding, dim=1).item())
    _sync(torch, model["device"])
    model["timing"]["sv"] += time.perf_counter() - start
    if score < frozen.PRIMARY_THRESHOLD:
        return ""

    _sync(torch, model["device"])
    start = time.perf_counter()
    with torch.inference_mode():
        pair_abs = torch.abs(enrollment_embedding * command_embedding)
        concentration = float((pair_abs.max() / pair_abs.sum()).item())
    _sync(torch, model["device"])
    model["timing"]["b29"] += time.perf_counter() - start
    if concentration < frozen.B29_CUTOFF:
        return ""

    _sync(torch, model["device"])
    start = time.perf_counter()
    text = frozen.decode_asr(model["asr"], command_waveform)
    _sync(torch, model["device"])
    model["timing"]["asr"] += time.perf_counter() - start
    return text
