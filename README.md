# AREWA AI

AREWA AI is an experimental, from-scratch text-conditioned video diffusion research prototype. It is a learning foundation, not a finished commercial video generator.

## Current capabilities
- A small 3D-convolutional denoiser initialized from random weights.
- Explicit temporal self-attention across video frames.
- UTF-8 byte-based prompt conditioning (a simple baseline, not a full language tokenizer).
- DDPM noise scheduling, training loss, and reverse sampling.
- Video-to-frame dataset preparation and a frame-folder loader.
- Training loop, validation loss evaluation, and GIF export from a trained checkpoint.

## Important limitations
- No pretrained model or pretrained weights are loaded.
- A newly initialized model produces noise-like output until trained on a suitable dataset.
- Temporal attention improves the architecture's ability to relate frames; it does not guarantee coherent motion.
- This tiny model is not expected to produce high-quality or semantically reliable videos.
- Training a capable video model requires a large, properly licensed dataset and substantial GPU compute. An Android phone alone is not suitable for that scale of training.

## Install

\`\`\`bash
pip install -r requirements.txt
\`\`\`

## Prepare data

\`\`\`bash
python -m tools.prepare_videos --input raw_videos --output data/train --frames 8 --size 64
\`\`\`

Use separate source videos for validation and place their extracted clips in \`data/val\`. See [docs/DATA_AND_TRAINING.md](docs/DATA_AND_TRAINING.md).

## Train from random initialization

\`\`\`bash
python -m training.train --data data/train
\`\`\`

Checkpoints are written to \`runs/arewa_ai/\`. No pretrained checkpoint is downloaded or loaded.

## Evaluate

\`\`\`bash
python -m training.evaluate --data data/val --checkpoint runs/arewa_ai/latest.pt
\`\`\`

## Generate a GIF

After training has produced \`runs/arewa_ai/latest.pt\`:

\`\`\`bash
python -m inference.generate --prompt "a person walking in a green field"
\`\`\`

The GIF is saved to \`generated/arewa_ai.gif\`. An untrained checkpoint will not produce meaningful video.

## Tests

\`\`\`bash
python -m pytest
\`\`\`

## Next engineering milestones
1. Run automated tests on CPU and a small synthetic dataset.
2. Improve caption representation beyond byte-average embeddings.
3. Add robust train/validation manifests and video-quality metrics.
4. Benchmark memory and throughput on suitable compute before scaling up.
