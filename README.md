# AREWA AI

**An independent AI video-generation research project built from scratch.**

AREWA AI is the current project name. The initial milestone is a small, educational video-diffusion research prototype with randomly initialized weights. It does not download or load pretrained models or pretrained checkpoints.

## Current milestone

- A compact 3D convolutional denoiser for short video clips.
- Simple prompt conditioning using a small trainable text embedding.
- A DDPM-style noise-prediction training objective.
- A frame-folder dataset loader and a minimal training script.
- Unit tests for model tensor shapes and diffusion utilities.

This is an early research foundation, **not yet a text-to-video product**. It will not generate convincing videos until it has been trained on a suitable video dataset with substantial compute.

## Requirements

- Python 3.10+
- PyTorch
- Pillow
- NumPy

Install:

```bash
python -m pip install -r requirements.txt
```

## Prepare training data

Create one folder per clip. Each clip folder contains ordered image frames:

```text
data/videos/
  clip_0001/
    0001.jpg
    0002.jpg
    ...
  clip_0002/
    0001.jpg
    0002.jpg
    ...
```

For this prototype, each clip should contain at least the configured number of frames. Use video data that you have permission to use.

## Train

```bash
python -m training.train --config configs/base.json --data data/videos
```

Training starts from random initialization. Checkpoints are written to `runs/arewa_ai/`.

## Important limitations

- This prototype is intentionally tiny and is for validating the training pipeline.
- Training a useful video model from random initialization requires a large, legally usable dataset, powerful GPUs, storage, and extensive experimentation.
- An Android phone can be used to manage the repository and edit code, but it is not suitable for training a capable video-generation model.
- No pretrained weights are included or fetched by this project.

## Project principles

1. Keep the project name **AREWA AI**.
2. Build and document the model components ourselves.
3. Do not silently load pretrained weights.
4. Track experiments and evaluate results honestly.
5. Protect API keys, credentials, and private data; never commit secrets.

## License

No license has been selected yet. Until one is added, the default copyright rules apply.
