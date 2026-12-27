# AREWA AI data and training workflow

AREWA AI is an experimental video-diffusion research project. The network starts from random initialization; no pretrained weights are loaded.

## Dataset layout

Keep training and validation clips separate to avoid evaluating on clips seen during training:

```text
data/
  train/
    person_walking/
      0001.jpg
      0002.jpg
      0003.jpg
    car_driving/
      0001.jpg
      0002.jpg
  val/
    person_walking_side_view/
      0001.jpg
      0002.jpg
```

Each clip folder is one example. Its folder name becomes the baseline text prompt (underscores and hyphens are changed to spaces). Use only videos and frames you own or are licensed to use. Keep frames in chronological order and avoid mixing unrelated scenes in one folder.

## Prepare frames

```bash
python -m tools.prepare_videos --input raw_videos --output data/train --frames 8 --size 64
```

Prepare validation clips separately, for example by placing selected source videos in `raw_validation/` and running the same command with `--input raw_validation --output data/val`.

## Train from random initialization

```bash
pip install -r requirements.txt
python -m training.train --data data/train
```

The current baseline creates a new model with random weights each run. It does not resume from checkpoints automatically.

## Evaluate a checkpoint

```bash
python -m training.evaluate --data data/val --checkpoint runs/arewa_ai/latest.pt
```

The reported noise-prediction MSE is a debugging metric, not a complete measure of visual quality or prompt adherence. Review generated samples as well.

## Current limitations

- The byte-level prompt encoder is a minimal baseline, not a capable language model.
- The model is small and trained at low resolution; it is not expected to produce coherent, production-quality videos.
- Training from scratch requires substantial diverse video data and accelerator compute. A phone CPU can run tiny tests, but practical video-model training is not realistic on a typical Android phone.
- This project intentionally does not download pretrained model weights.
