"""Preflight checks for the AREWA AI foundation-training stage."""
import argparse
import json
from pathlib import Path

import torch

from tools.validate_dataset import validate_dataset


def check_config(config):
    """Return configuration problems before any dataset or model work begins."""
    problems = []
    if config.get("stage") != "foundation":
        problems.append("config stage must be 'foundation'")

    positive_fields = (
        "image_size", "num_frames", "batch_size", "epochs",
        "learning_rate", "num_diffusion_steps", "base_channels",
        "text_embed_dim", "text_layers", "text_heads", "max_text_length",
        "gradient_accumulation_steps",
    )
    for field in positive_fields:
        value = config.get(field)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            problems.append(f"{field} must be a positive number")

    if config.get("image_size", 0) < 32:
        problems.append("foundation pilot requires image_size >= 32")
    if config.get("num_frames", 0) < 2:
        problems.append("foundation pilot requires num_frames >= 2")
    if config.get("text_vocab_size", 0) < 257:
        problems.append("text_vocab_size must be >= 257 for UTF-8 byte tokenization")
    embed_dim = config.get("text_embed_dim", 0)
    heads = config.get("text_heads", 0)
    if isinstance(embed_dim, int) and isinstance(heads, int) and heads > 0 and embed_dim % heads:
        problems.append("text_embed_dim must be divisible by text_heads")
    channels = config.get("base_channels", 0)
    if isinstance(channels, int) and channels > 0 and channels % 8:
        problems.append("base_channels must be divisible by 8 for GroupNorm")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/foundation_pilot.json")
    parser.add_argument("--data", default="data/videos")
    parser.add_argument("--train-manifest", default="data/manifests/train.jsonl")
    parser.add_argument("--val-manifest", default="data/manifests/val.jsonl")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    problems = check_config(config)
    num_frames = config.get("num_frames", 8)

    reports = {}
    for label, manifest in (("train", args.train_manifest), ("validation", args.val_manifest)):
        report = validate_dataset(args.data, manifest, num_frames)
        reports[label] = report
        print(f"{label}: {report['valid_clips']}/{report['clips']} valid clips; {report['frames']} frames")
        for issue in report["issues"]:
            problems.append(f"{label} dataset: {issue}")

    if reports.get("train") and reports.get("validation"):
        def clip_paths(manifest_path):
            paths = set()
            path = Path(manifest_path)
            if not path.is_file():
                return paths
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    folder = Path(item["frames"])
                    if not folder.is_absolute():
                        folder = Path(args.data) / folder
                    paths.add(str(folder.resolve()))
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
            return paths

        overlap = clip_paths(args.train_manifest) & clip_paths(args.val_manifest)
        if overlap:
            problems.append(f"train/validation leakage: {len(overlap)} source clip folder(s) appear in both manifests")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"accelerator: CUDA — {props.name}, {props.total_memory / (1024**3):.1f} GiB")
    else:
        print("accelerator: CPU only — suitable for tests, not full-scale video training")
        problems.append("no CUDA GPU detected; obtain an available GPU runtime before starting the real foundation run")

    if problems:
        print("FOUNDATION PREFLIGHT: NOT READY")
        for problem in problems:
            print(f"- {problem}")
        raise SystemExit(1)

    print("FOUNDATION PREFLIGHT: READY")
    print("All checks passed. This confirms readiness only; it does not train the model.")


if __name__ == "__main__":
    main()
