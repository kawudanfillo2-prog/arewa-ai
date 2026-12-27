# AREWA AI first end-to-end smoke test

This check verifies that the current randomly initialized model can load a tiny
synthetic frame-folder dataset, execute two optimizer steps, and save a
checkpoint plus CSV metrics.

## Run locally or in Google Colab

```bash
pip install -r requirements.txt
python -m tools.smoke_test
```

The script creates a temporary synthetic dataset and a very small CPU-friendly
configuration. It does not download model weights, call an external AI API, or
require a GPU. A GPU may be used automatically if PyTorch detects one.

## What a PASS means

- The dataset loader returned video tensors and captions.
- The model forward and backward passes completed.
- The optimizer completed two steps.
- `latest.pt` and `metrics.csv` were written.

## What a PASS does not mean

The synthetic moving-shape clips are deliberately simple. Passing this check
does not demonstrate useful text-to-video generation, realistic motion, or
successful training on real videos. Those require a licensed, captioned video
dataset, substantially more compute, and separate quality evaluation.
