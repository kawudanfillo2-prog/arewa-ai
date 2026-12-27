# Free cloud training (Google Colab)

AREWA AI is trained from random initialization. This guide uses a free Colab runtime when Google makes one available. Free GPU access is not guaranteed, may be rate-limited, and sessions can disconnect. Do not enter payment details or enable paid compute for this project.

## 1. Open a new Colab notebook
Open https://colab.research.google.com/ and create a new notebook. In **Runtime → Change runtime type**, choose a GPU only if a free GPU option is offered. If none is offered, use CPU for the small smoke test only.

## 2. Clone the repository
Run:

```bash
!git clone https://github.com/kawudanfillo2-prog/arewa-ai.git
%cd arewa-ai
!python -m pip install -r requirements.txt
```

## 3. Upload your own training videos
Use videos you own or have permission to use. In a Colab cell:

```python
from google.colab import files
uploaded = files.upload()  # select a ZIP containing one folder per caption/category
```

Then extract the ZIP (replace the filename with the uploaded ZIP name):

```bash
!mkdir -p raw_videos
!unzip -q YOUR_DATASET.zip -d raw_videos
!python -m tools.prepare_videos --input raw_videos --output data/videos --frames 8 --size 64
!python -m tools.build_manifest --data data/videos --output data/manifests --val-fraction 0.1 --seed 42
!python -m tools.validate_dataset --data data/videos --manifest data/manifests/train.jsonl --min-frames 8
```

Expected layout inside the ZIP: `some_caption_or_category/video_001.mp4`. Captions generated from folder names are only placeholders; edit the manifest captions to describe the clip accurately.

## 4. Run a tiny training smoke test
This checks that the data/model/training path executes; it does **not** mean the model has learned useful video generation.

```bash
!python -m training.train --data data/videos --manifest data/manifests/train.jsonl --max-steps 2
```

If that succeeds, start a longer experiment by omitting `--max-steps`:

```bash
!python -m training.train --data data/videos --manifest data/manifests/train.jsonl
```

For low memory, reduce `batch_size` in `configs/base.json` and increase `gradient_accumulation_steps`. Start with a small dataset and monitor the runtime. A free Colab session can end at any time.

## 5. Save results before the session ends
Checkpoints and metrics are written under `runs/arewa_ai/`. Download them before disconnecting:

```python
from google.colab import files
files.download("runs/arewa_ai/latest.pt")
files.download("runs/arewa_ai/metrics.csv")
```

Keep checkpoints private if your dataset or generated content is private. Do not commit large datasets or checkpoints to GitHub.

## From-scratch guarantee and limits
The model and text encoder start with randomly initialized trainable weights; this workflow does not download pretrained model weights. The byte mapping is deterministic, not a pretrained tokenizer. A few steps on a small dataset are only a pipeline test. Meaningful text-to-video quality needs a large, diverse, licensed dataset and extensive GPU training. Free compute is a convenience, not a dependable training service.
