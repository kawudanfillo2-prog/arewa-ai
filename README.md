# AREWA AI

AREWA AI is an experimental, from-scratch text-conditioned video diffusion research prototype. It is designed as a learning foundation, not as a finished commercial video generator.

## Current capabilities
- A small 3D-convolutional denoiser initialized from random weights.
- UTF-8 byte-based prompt conditioning (a simple baseline, not a full language tokenizer).
- DDPM noise scheduling, training loss, and reverse sampling.
- Frame-folder dataset loader and a basic training loop.
- GIF export from a trained checkpoint.

## Important limitations
- No pretrained model or pretrained weights are loaded.
- A newly initialized model produces noise-like output until it has been trained on a suitable dataset.
- The model is intentionally tiny and is not expected to produce high-quality or semantically reliable videos.
- Training a capable video model requires a large, licensed dataset and substantial GPU compute. An Android phone alone is not suitable for that scale of training.

## Dataset layout
Put each clip in its own folder. Each folder should contain at least the configured number of ordered JPG, JPEG, PNG, or WEBP frames.

```text
data/videos/
  clip_a/
    0001.jpg
    0002.jpg
    ...
  clip_b/
    0001.jpg
    0002.jpg
    ...
```

The folder name becomes the training prompt, with underscores and hyphens converted to spaces.

## Setup and train
Install dependencies in a Python environment with PyTorch:

```bash
pip install -r requirements.txt
python -m training.train --data data/videos
```

Training starts from random initialization and writes checkpoints to `runs/arewa_ai/`.

## Generate a GIF
After training has produced `runs/arewa_ai/latest.pt`:

```bash
python -m inference.generate --prompt "a person walking in a green field"
```

The generated GIF is saved to `generated/arewa_ai.gif` by default. Generation from an untrained checkpoint will not produce meaningful video.

## Next engineering milestones
1. Run automated tests and validate sampling on a small synthetic batch.
2. Improve temporal consistency and prompt representation.
3. Add reproducible data preparation and evaluation.
4. Benchmark on available compute before increasing model size.
