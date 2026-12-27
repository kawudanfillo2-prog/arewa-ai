# AREWA AI

AREWA AI is an experimental, from-scratch text-conditioned video diffusion research prototype. It is a learning foundation, not a finished commercial video generator.

## Current capabilities
- A small 3D-convolutional denoiser initialized from random weights.
- UTF-8 byte-based prompt conditioning (a simple baseline, not a full language tokenizer).
- DDPM noise scheduling, training loss, and reverse sampling.
- Video-to-frame dataset preparation and a frame-folder loader.
- Training loop and GIF export from a trained checkpoint.

## Important limitations
- No pretrained model or pretrained weights are loaded.
- A newly initialized model produces noise-like output until trained on a suitable dataset.
- This tiny model is not expected to produce high-quality or semantically reliable videos.
- Training a capable video model requires a large, properly licensed dataset and substantial GPU compute. An Android phone alone is not suitable for that scale of training.

## Prepare a dataset
Install dependencies:

```bash
pip install -r requirements.txt
```

Put source video files in a folder, then extract evenly spaced frames:

```bash
python -m tools.prepare_videos --input raw_videos --output data/videos --frames 8 --size 64
```

Each video becomes a folder of ordered JPG frames. Its filename becomes the training prompt. The script center-crops frames to square format, so keep important subjects near the center. Use videos you own or have permission to use.

Expected layout:

```text
data/videos/
  person_walking/
    0001.jpg
    0002.jpg
    ...
  car_driving/
    0001.jpg
    0002.jpg
    ...
```

## Train from random initialization

```bash
python -m training.train --data data/videos
```

Checkpoints are written to `runs/arewa_ai/`. No pretrained checkpoint is downloaded or loaded.

## Generate a GIF

After training has produced `runs/arewa_ai/latest.pt`:

```bash
python -m inference.generate --prompt "a person walking in a green field"
```

The GIF is saved to `generated/arewa_ai.gif`. An untrained checkpoint will not produce meaningful video.

## Next engineering milestones
1. Run automated tests and validate sampling on a small synthetic batch.
2. Add captions beyond folder-name prompts and improve temporal consistency.
3. Add dataset quality checks, train/validation splits, and evaluation.
4. Benchmark on suitable compute before increasing model size.
