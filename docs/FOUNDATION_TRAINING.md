# AREWA AI — Foundation Training (Task 1 of 6)

## Goal
Train the from-scratch 3D video denoiser to predict diffusion noise on short, chronological clips. All model weights, byte embeddings, and Transformer parameters start from random initialization. No pretrained checkpoint or tokenizer is loaded.

## Pilot configuration
`configs/foundation_pilot.json` starts conservatively at 64x64 RGB, 8 frames, batch size 1, gradient accumulation 4, and two epochs. This is a pipeline pilot, not a claim of production video quality.

## Data requirements
- Use only videos you own or are licensed to use.
- Prepare one folder of chronologically ordered frames per source video.
- Provide accurate, non-empty captions in Hausa or English.
- Keep at least two independent source clips so train/validation can be split without leakage.
- Do not put frames from the same source video in both splits.

## Prepare and validate
```bash
python -m tools.prepare_videos --input raw_videos --output data/videos --frames 8 --size 64
python -m tools.build_manifest --data data/videos --output data/manifests --val-fraction 0.1 --seed 42
python -m tools.validate_dataset --data data/videos --manifest data/manifests/train.jsonl --min-frames 8
python -m tools.validate_dataset --data data/videos --manifest data/manifests/val.jsonl --min-frames 8
```

Run the full preflight (requires a real dataset and CUDA GPU):
```bash
python -m tools.foundation_preflight --config configs/foundation_pilot.json
```

## Start the foundation pilot
Only after preflight reports READY:
```bash
python -m training.train --config configs/foundation_pilot.json --data data/videos --manifest data/manifests/train.jsonl
python -m training.evaluate --config configs/foundation_pilot.json --data data/videos --manifest data/manifests/val.jsonl --checkpoint runs/foundation/latest.pt
```

## Promotion gate
Task 1 is not complete until a real-data run finishes, a checkpoint reloads, validation loss is recorded, and sample clips are inspected for visual quality. A passing CPU CI smoke test is not evidence of successful foundation training.

## Current execution constraint
The project owner's current setup is Android-only with no local GPU. The code and checks can be prepared on GitHub for free, but a real training run needs an available cloud GPU session and a captioned dataset. The preflight deliberately blocks a full run when CUDA is unavailable rather than pretending CPU smoke training is a meaningful video-training run.
