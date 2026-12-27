# AREWA AI — Video sourcing, rights and storage

## First candidate: FineVideo (Creative Commons)

Dataset page: https://huggingface.co/datasets/HuggingFaceFV/finevideo

FineVideo describes itself as a collection of 43,751 YouTube videos shared under Creative Commons licences, with provenance information. The dataset card reports roughly 673 GB and requires users to acknowledge its terms. Every clip's original licence and attribution conditions still apply. The maintainers also require users who host/share a copy to include the dataset terms and to keep their copy updated when validated removals are announced.

**Do not download the full dataset for the pilot.** It is far too large for this project’s current Android/no-GPU setup. First open the dataset page, read and accept its current access terms, then select a tiny sample (for example 5–20 clips) whose per-video licence permits the intended use. Check whether the licence is CC BY, CC BY-SA, CC BY-NC, or another variant before downloading. Do not treat "Creative Commons" as one universal permission.

Dataset page and terms can change:
- https://huggingface.co/datasets/HuggingFaceFV/finevideo
- https://huggingface.co/datasets/HuggingFaceFV/finevideo/discussions

## Sources we must not scrape indiscriminately

- YouTube and Facebook public visibility does not grant permission to download or use a video for model training.
- Do not bypass login, DRM, download restrictions, or platform controls.
- Do not use a clip unless its specific licence or the rightsholder's written permission covers downloading, processing, and AI training.
- Avoid CC BY-NC for a model intended for commercial release; avoid CC BY-ND for training transformations unless you have separate permission.
- Keep creator, source URL, exact licence URL, attribution text, source ID, and retrieval date for every clip.

Creative Commons explains that NC and ND restrictions affect reuse for AI training: https://creativecommons.org/wp-content/uploads/2025/05/Using-CC-licensed-Works-for-AI-Training.pdf

## Recommended pilot workflow

1. User accepts FineVideo's current terms on Hugging Face (if eligible).
2. Select only a small set of individual clips with suitable per-item licences.
3. Download those clips to a private working folder or approved dataset storage. Do not commit video binaries to this Git repository.
4. Create `data/manifests/source_manifest.csv` with these columns:
   - `path`: local video path
   - `caption`: accurate description of visible action
   - `source_url`: original video page
   - `license`: exact licence identifier (for example CC-BY-4.0)
   - `license_url`: URL to the exact licence
   - `creator`: creator/channel
   - `attribution`: required attribution text
   - `source_id`: stable source/dataset ID
5. Run the audit script below. It computes file SHA-256, size, duration, FPS, frame count, resolution, caption checks, and duplicate detection.
6. Review the JSON/CSV report. Only then run the train/validation split and the foundation pilot.
7. Store the actual videos in an access-controlled dataset bucket or Hugging Face dataset repository, not in Git history. Keep only manifests, attribution, checksums, and reports in this code repository.

## Audit command

```bash
python -m tools.audit_video_dataset \
  --manifest data/manifests/source_manifest.csv \
  --report runs/video_dataset_audit.json \
  --output-manifest runs/audited_video_manifest.csv
```

The audit uses OpenCV (already listed in requirements.txt). It does not upload, publish, or train on the videos. It exits non-zero when files are missing/unreadable, captions or rights fields are missing, or duplicate content is found.

## Current project status

No external videos have been downloaded, licensed, uploaded, or used for training by this script. The FineVideo page is a candidate source only. A human must accept its terms and check each clip's licence before acquisition. This avoids falsely claiming that public YouTube/Facebook videos are free to train on.
