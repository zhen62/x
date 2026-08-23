# XH-202615 Frozen Offline Submission

This package implements the official `load_model(model_path, device)` and
`infer_model(model, device, sample)` interface for the frozen system:

- B12E1-B fold3 SV;
- cosine threshold `0.42300000000000004`;
- B29 concentration veto with strict cutoff `< 0.021`;
- B10E1-B merged Paraformer ASR.

## Offline contract

All model weights, WeSpeaker configuration, Paraformer configuration,
tokenizer, segmentation dictionary, CMVN, and the tested FunASR source are
inside this directory. `load_model` verifies every critical asset and enables
a process-level network guard before importing model loaders. Missing or
changed assets, network access, or a non-local ASR model path cause startup to
fail.

No OOF file, label, fold routing, ensemble, training manifest, or threshold
override is used by inference.

## Layout

```text
submission/
├── run_test.py
├── official_interface.py
├── official_evaluation_utils.py
├── submission_runner.py
├── offline_runtime.py
├── models/
│   ├── fold3_best.pt
│   └── paraformer_lora_merged.pt
├── configs/
│   └── wespeaker/{config.yaml,avg_model.pt}
├── assets/
│   ├── paraformer/{config.yaml,configuration.json,tokens.json,seg_dict,am.mvn,model.pt}
│   └── FunASR-v1.4.0/
├── requirements.txt
└── README.md
```

`assets/paraformer/model.pt` is a package-local relative symlink to the frozen
merged ASR checkpoint, avoiding a duplicate 840 MiB weight file.

## Run

```bash
python submission/run_test.py \
  --data-root /path/to/data \
  --test-json /path/to/test.json \
  --model-path /absolute/path/to/submission \
  --device cuda:0 \
  --profile \
  --output result.json
```

The official sample schema is:

```json
{"唤醒音频名字":"...","唤醒文本名字":"...","识别音频名字":"...","识别文本名字":"..."}
```

Inference reads only the two audio fields. Reference text is used only after
`infer_model` returns to construct evaluation output when labels are supplied.

## CUDA

The validated environment uses PyTorch 2.7.1 with CUDA 11.8, within the
competition requirement CUDA <= 12.4. Install the PyTorch build appropriate
for the target CUDA driver while retaining the stated API-compatible version.
