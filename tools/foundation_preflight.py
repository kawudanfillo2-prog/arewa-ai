"""Preflight checks for the AREWA AI foundation-training stage."""
import argparse
import json
from pathlib import Path

import torch

from tools.validate_dataset import validate_dataset


def check_config(config):
    """Return configuration problems before any dataset or model work begins."""
    problems = []
    if not isinstance(config, dict):
        return ["config must be a JSON object"]

    if config.get("stage") != "foundation":
        problems.append("config stage must be 'foundation'")

    positive_fields = (
        "image_size", "num_frames", "batch_size", "epochs",
        "learning_rate", "num_diffusion_steps", "base_channels",
        "text_embed_dim", "text_layers", "text_heads", "max_text_length",
        "gradient_accumulation_steps",
    )
    integer_fields = set(positive_fields) - {"learning_rate"}
    for field in positive_fields:
        value = config.get(field)
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or value <= 0):
            problems.append(f"{field} must be a positive number")
        elif field in integer_fields and not isinstance(value, int):
            problems.append(f"{field} must be an integer")

    image_size = config.get("image_size")
    if isinstance(image_size, int) and not isinstance(image_size, bool) and image_size < 32:
        problems.append("foundation pilot requires image_size >= 32")
    num_frames = config.get("num_frames")
    if isinstance(num_frames, int) and not isinstance(num_frames, bool) and num_frames < 2:
        problems.append("foundation pilot requires num_frames >= 2")
    vocab_size = config.get("text_vocab_size")
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 257:
        problems.append("text_vocab_size must be an integer >= 257 for UTF-8 byte tokenization")
    embed_dim = config.get("text_embed_dim")
    heads = config.get("text_heads")
    if (isinstance(embed_dim, int) and not isinstance(embed_dim, bool)
            and isinstance(heads, int) and not isinstance(heads, bool)
            and heads > 0 and embed_dim % heads):
        problems.append("text_embed_dim must be divisible by text_heads")
    channels = config.get("base_channels")
    if isinstance(channels, int) and not isinstance(channels, bool) and channels > 0 and channels % 8:
        problems.append("base_channels must be divisible by 8 for GroupNorm")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/foundation_pilot.json")
    parser.add_argument("--data", default="data/videos")
    parser.add_argument("--train-manifest", default="data/manifests/train.jsonl")
    parser.add_argument("--val-manifest", default="data/manifests/val.jsonl")
    args = parser.parse_args()

    try:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"FOUNDATION PREFLIGHT: NOT READY\n- cannot read config: {error}")
        raise SystemExit(1) from error

    problems = check_config(config)
    if problems:
        print("FOUNDATION PREFLIGHT: NOT READY")
        for problem in problems:
            print(f"- {problem}")
        raise SystemExit(1)

    num_frames = config["num_frames"]
    reports = {}
    for label, manifest in (("train", args.train_manifest), ("validation", args.val_manifest)):
        try:
            report = validate_dataset(args.data, manifest, num_frames)
        except (OSError, ValueError) as error:
            problems.append(f"{label} dataset: could not validate manifest: {error}")
            continue
        reports[label] = report
        print(f"{label}: {report['valid_clips']}/{report['clips']} valid clips; {report['frames']} frames")
        for issue in report["issues"]:
            problems.append(f"{label} dataset: {issue}")

    if "train" in reports and "validation" in reports:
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
