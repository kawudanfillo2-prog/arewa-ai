# AREWA AI

AREWA AI is an experimental, from-scratch text-conditioned video diffusion research prototype.

## Current capabilities
- Randomly initialized 3D-convolutional video denoiser.
- Temporal self-attention across video frames.
- Trainable byte-level Transformer text encoder, initialized randomly.
- DDPM noise schedule, training loss, reverse sampling and GIF export.
- Video-to-frame dataset preparation, frame-folder loading, training and evaluation scripts.

## From-scratch guarantee
No pretrained model, pretrained tokenizer, pretrained embedding, or pretrained weights are downloaded or loaded. UTF-8 bytes are mapped deterministically to token IDs; the Transformer that learns their representations is initialized randomly and trained jointly with the video denoiser.

## Important limitations
This is a small research prototype, not a finished video generator. An untrained model produces noise-like output. A capable text-to-video model requires a large licensed video-caption dataset, substantial GPU compute, long training runs, and careful evaluation. Android-only CPU testing can validate code on tiny examples but cannot realistically train a high-quality video model.

## Install
```bash
pip install -r requirements.txt
```

## Prepare training data
```bash
python -m tools.prepare_videos --input raw_videos --output data/train --frames 8 --size 64
```
Use distinct source videos for validation and place their extracted frame folders under `data/val`.

## Train from random initialization
```bash
python -m training.train --data data/train
```

## Evaluate
```bash
python -m training.evaluate --data data/val --checkpoint runs/arewa_ai/latest.pt
```

## Generate a GIF
```bash
python -m inference.generate --prompt "a person walking in a green field"
```
Generation requires a trained checkpoint. An untrained checkpoint will not produce meaningful video.

## Tests
```bash
python -m pytest
```

## Next milestones
1. Validate the complete pipeline on synthetic clips and CPU.
2. Add caption/video manifests and robust data splitting.
3. Add text-video alignment and temporal quality metrics.
4. Profile memory and throughput before scaling up.
