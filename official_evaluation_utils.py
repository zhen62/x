"""Post-inference formatting and metrics for the XH-202615 official interface."""


def _edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for row_index, ref_char in enumerate(reference, start=1):
        current = [row_index]
        for column_index, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                previous[column_index] + 1,
                current[column_index - 1] + 1,
                previous[column_index - 1] + (ref_char != hyp_char),
            ))
        previous = current
    return previous[-1]


def build_official_output(samples, inference_results, duration, log=print):
    output_results = []
    total_errors = total_reference_chars = 0
    labels_available = all(
        "识别文本名字" in sample or "识别文本" in sample for sample in samples
    )

    for sample, inference in zip(samples, inference_results):
        audio_key = "识别音频名字" if "识别音频名字" in sample else "识别音频"
        if "识别文本名字" in sample:
            label = str(sample["识别文本名字"] or "")
        elif "识别文本" in sample:
            log(f"[!] 非官方标签字段 schema: {sorted(sample.keys())}")
            log("[!] 显式兼容映射: 识别文本->识别文本名字")
            label = str(sample["识别文本"] or "")
        else:
            label = ""
        content = str(inference.get("content", ""))
        if labels_available and label:
            errors = _edit_distance(label, content)
            total_errors += errors
            total_reference_chars += len(label)
            sample_cer = errors / len(label)
        else:
            sample_cer = ""
        output_results.append({
            "id": sample.get(audio_key, sample.get("id")),
            "content": content,
            "label": label,
            "cer": sample_cer,
        })

    final_cer = (
        total_errors / total_reference_chars
        if labels_available and total_reference_chars
        else None
    )
    return {"result": {
        "results": output_results,
        "final_cer": final_cer,
        "duration": duration,
    }}
