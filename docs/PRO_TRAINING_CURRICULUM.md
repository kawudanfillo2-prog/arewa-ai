# AREWA AI — Three-Stage From-Scratch Training Curriculum

This curriculum covers the three requested tracks: foundation training, temporal learning, and language conditioning. All trainable weights start from random initialization. Do not load pretrained weights, embeddings, or a pretrained tokenizer.

## Important prerequisite

A successful CI smoke test proves only that the small synthetic CPU pipeline executes. It does not train a useful video generator. Real training must use a legally usable, captioned video dataset and an available accelerator. The current Android-only, no-GPU setup can prepare data and run tiny checks, but cannot realistically train a capable video model.

## Stage 1 — Foundation video denoising

Goal: teach the 3D denoiser to predict diffusion noise on short clips.

1. Prepare clips with consistent frame order and RGB frames.
2. Create clip-level train/validation manifests; keep all frames from one source clip in the same split.
3. Validate every clip and caption before training.
4. Start with low resolution and short clips for a pilot run.
5. Track training loss and held-out validation loss; save checkpoints regularly.
6. Do not progress based only on a falling training loss. Check validation loss and sample outputs.

Suggested pilot: 64x64, 8 frames, small batch, 1–2 epochs. This is a pipeline/data sanity check, not a quality target.

## Stage 2 — Temporal learning

Goal: improve continuity across adjacent frames and preserve motion.

1. Use clips with real consecutive frames, not independently shuffled images.
2. Ensure frame extraction preserves chronological order and a consistent sampling rate.
3. Evaluate temporal stability on held-out clips, not only per-frame denoising loss.
4. Compare generated clips for flicker, identity drift, object deformation, and motion discontinuity.
5. Increase clip length only after the short-clip run is stable.

The current model contains temporal attention, but that alone does not prove it has learned realistic motion. Temporal quality requires suitable sequential video data and dedicated evaluation.

## Stage 3 — Language and prompt conditioning

Goal: learn associations between captions and visual content using the trainable byte-level text encoder.

1. Use descriptive captions that state subject, action, setting, camera/viewpoint, and important attributes.
2. Include Hausa and English captions only when both are paired accurately with the same visual content.
3. Keep captions in the training manifest; do not use empty captions.
4. Test on captions and combinations withheld from training.
5. Check whether changing the prompt changes the subject/action as intended, while preserving temporal coherence.

The byte tokenizer is deterministic, but its Transformer encoder is randomly initialized and must learn language-to-video associations from the dataset. It is not a pretrained language model and will need substantial paired data.

## Promotion gates

Do not call a stage complete until:
- the training run finishes and its checkpoint can be loaded;
- validation metrics are recorded;
- sample outputs are inspected;
- no data leakage between train and validation clips is found;
- the next stage's dataset and compute budget are available.

## Reproducible run commands

Install dependencies and prepare a dataset as described in the root README. Then run:

```bash
python -m tools.validate_dataset --data data/videos --min-frames 8 --report runs/dataset_report.json
python -m tools.build_manifest --data data/videos --output data/manifests --val-fraction 0.1 --seed 42
python -m training.train --data data/videos --manifest data/manifests/train.jsonl --max-steps 2
python -m training.evaluate --data data/videos --manifest data/manifests/val.jsonl --checkpoint runs/arewa_ai/latest.pt
```

The two-step command is only a smoke/pilot check. Remove `--max-steps 2` for a longer run after confirming hardware, storage, dataset size, and validation behavior.

## Current status

The repository contains a research prototype with a 3D denoiser, temporal attention, a randomly initialized byte-level Transformer, diffusion training, dataset tools, checkpointing, and CPU CI. The three stages above are a training plan; none should be reported as completed until a real dataset training run and its validation evidence exist.
