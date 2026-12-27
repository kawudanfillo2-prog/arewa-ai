# AREWA AI

An experimental text-conditioned video diffusion research prototype built from random initialization.

## From-scratch policy
No pretrained model, pretrained tokenizer, pretrained embeddings, or pretrained weights are used. UTF-8 bytes are mapped deterministically to IDs and a trainable Transformer learns representations from random initialization.

## Current prototype
- 3D convolutional video denoiser and temporal attention.
- Byte-level trainable Transformer text encoder.
- DDPM training and reverse sampling.
- Video frame extraction, caption manifests, and clip-level train/validation split.
- Resumable training checkpoints and gradient accumulation.
- Training, evaluation, inference and CPU CI workflow.

## Important limitations
This is research code, not a production-quality video generator. An untrained model produces noise. Useful text-to-video quality requires a large, legally usable captioned-video dataset and substantial GPU compute. An Android phone without a GPU is suitable for repository work and tiny code checks, not large-scale training.

## Install
```bash
pip install -r requirements.txt
```

## Prepare frames from videos
```bash
python -m tools.prepare_videos --input raw_videos --output data/videos --frames 8 --size 64
```
Use videos you own or are licensed to use. Folder names become initial captions; edit captions in the manifest for better descriptions.

## Validate a dataset before training

Check frame counts, missing folders, unreadable images, duplicate clip entries, and captions:

\x60\x60\x60bash
python -m tools.validate_dataset --data data/videos --min-frames 8 --report runs/dataset_report.json
\x60\x60\x60

Validate a prepared manifest instead:

\x60\x60\x60bash
python -m tools.validate_dataset --data data/videos --manifest data/manifests/train.jsonl --min-frames 8
\x60\x60\x60

The command exits with status 1 when it finds problems, so it can also be used in automation.

## Build clip-level manifests
```bash
python -m tools.build_manifest --data data/videos --output data/manifests --val-fraction 0.1 --seed 42
```
The split is made by source-video folder, not individual frames, to reduce train/validation leakage.

## Train from random initialization
```bash
python -m training.train --data data/videos --manifest data/manifests/train.jsonl
```

For a small smoke run, limit the number of optimizer steps:
```bash
python -m training.train --data data/videos --manifest data/manifests/train.jsonl --max-steps 2
```

Resume from a saved checkpoint:
```bash
python -m training.train --data data/videos --manifest data/manifests/train.jsonl --resume runs/arewa_ai/latest.pt
```
Set `gradient_accumulation_steps` in `configs/base.json` to accumulate gradients across batches when memory is limited.

## Evaluate on held-out clips
```bash
python -m training.evaluate --data data/videos --manifest data/manifests/val.jsonl --checkpoint runs/arewa_ai/latest.pt
```

## Generate
```bash
python -m inference.generate --prompt "a person walking in a green field"
```
Generation requires a trained checkpoint. An untrained checkpoint will not create meaningful video.

## Tests
```bash
python -m pytest -q
```

## Training metrics

Each optimizer step appends `epoch`, `step`, `loss`, and `learning_rate` to `runs/arewa_ai/metrics.csv`. The CSV is append-only, so it remains available when training resumes from a checkpoint. You can open it in a spreadsheet app on Android to inspect the loss curve. The metrics file is generated locally and is not committed to Git.

## Three-stage pro training curriculum

See [docs/PRO_TRAINING_CURRICULUM.md](docs/PRO_TRAINING_CURRICULUM.md) for the foundation, temporal-learning, and language-conditioning stages, validation gates, and reproducible pilot commands. These stages are a plan; do not treat them as completed until real-data training and validation have run.


## AREWA AI Studio UI and branding

- [Responsive Studio UI prototype](web/studio.html) — Dashboard, Text-to-Video, Image-to-Video, Video Editor, Projects, and Settings.
- [Brand mark](assets/brand/arewa-mark.svg) and [favicon](assets/brand/favicon.svg).
- [Brand and UI guide](docs/BRAND_AND_UI_GUIDE.md).

The UI is a frontend prototype only. It does not generate videos or connect to a trained checkpoint yet; see the guide for the integration roadmap.


### Interface preview gallery

Open the [AREWA AI Studio interface gallery](web/ui-gallery.html) for visual previews of the Dashboard, Text-to-Video workspace, Image-to-Video workspace, and Video Editor. The preview artwork is stored as editable SVG files in `assets/ui/`:

- [Dashboard preview](assets/ui/dashboard-preview.svg)
- [Text-to-Video preview](assets/ui/text-to-video-preview.svg)
- [Image-to-Video and Editor preview](assets/ui/media-workspace-preview.svg)

The interactive [Studio prototype](web/studio.html) and the gallery are frontend-only. Video rendering, image animation, persistent projects, and media export still require backend services and a trained model.


## Task 1 of 6 — Foundation training

See [Foundation Training guide](docs/FOUNDATION_TRAINING.md) and the conservative [foundation pilot config](configs/foundation_pilot.json). Before starting a real run, execute `python -m tools.foundation_preflight`; it checks train/validation manifests, captions, clip frames, config constraints, and CUDA availability. It intentionally blocks full training when no CUDA GPU or valid real dataset is available.
