# AREWA AI: first pipeline check

This is the quickest way to check that the repository can create frames, read a
manifest, build the model from random initialization, and execute a few training
steps. It does **not** demonstrate realistic video generation.

## Run in a fresh Python environment

From the repository root:

```bash
python -m pip install -r requirements.txt
python tools/make_toy_dataset.py --output data/toy_videos --clips 4 --frames 8 --size 64
python tools/validate_dataset.py --data data/toy_videos --manifest data/manifests/train.jsonl --num-frames 8
python training/train.py --config configs/base.json --data data/toy_videos --manifest data/manifests/train.jsonl --max-steps 2
```

If the validator's command-line options differ in your checkout, run
`python tools/validate_dataset.py --help` and use the displayed options. The
training command uses the repository's base configuration and writes a
checkpoint under `runs/arewa_ai/latest.pt`.

## What success means

- The toy generator writes four folders of eight small JPG frames.
- The JSONL manifest points to those folders and supplies a simple caption.
- Training can perform two optimizer steps and save a checkpoint.
- The model is initialized randomly; no pretrained weights or paid API are used.

The toy clips contain only simple moving shapes. They are strictly for testing
software flow and are far too small and simple to produce useful text-to-video
results. A real model needs a large, diverse, rights-cleared video dataset and
substantial accelerator compute. A phone CPU or a short free notebook session
cannot provide that training scale.
