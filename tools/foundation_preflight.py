"""Preflight checks for the AREWA AI foundation-training stage."""
import argparse
import json
from pathlib import Path

import torch

from tools.validate_dataset import validate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/foundation_pilot.json")
    parser.add_argument("--data", default="data/videos")
    parser.add_argument("--train-manifest", default="data/manifests/train.jsonl")
    parser.add_argument("--val-manifest", default="data/manifests/val.jsonl")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    problems = []
    if config.get("stage") != "foundation":
        problems.append("config stage must be 'foundation'")
    if config.get("image_size", 0) < 32 or config.get("num_frames", 0) < 2:
        problems.append("foundation pilot requires image_size >= 32 and num_frames >= 2")
    if config.get("batch_size", 0) < 1 or config.get("gradient_accumulation_steps", 0) < 1:
        problems.append("batch_size and gradient_accumulation_steps must be positive")
    if config.get("text_vocab_size", 0) < 257:
        problems.append("text_vocab_size must be >= 257 for UTF-8 byte tokenization")

    for label, manifest in (("train", args.train_manifest), ("validation", args.val_manifest)):
        report = validate_dataset(args.data, manifest, config["num_frames"])
        print(f"{label}: {report['valid_clips']}/{report['clips']} valid clips; {report['frames']} frames")
        for issue in report["issues"]:
            problems.append(f"{label} dataset: {issue}")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"accelerator: CUDA — {props.name}, {props.total_memory / (1024**3):.1f} GiB")
    else:
        print("accelerator: CPU only — suitable for tests, not full-scale video training")
        problems.append("no CUDA GPU detected; obtain a free/available GPU runtime before starting the real foundation run")

    if problems:
        print("FOUNDATION PREFLIGHT: NOT READY")
        for problem in problems:
            print(f"- {problem}")
        raise SystemExit(1)

    print("FOUNDATION PREFLIGHT: READY")
    print("All checks passed. This confirms readiness only; it does not train the model.")


if __name__ == "__main__":
    main()
