# FineVideo metadata import for AREWA AI

## Purpose

AREWA AI can use FineVideo Explorer's JSON annotations as a source for caption
and scene metadata experiments. The importer deliberately reads JSON only; it
does not download the 673 GB FineVideo repository or any MP4 media.

## Prepare files

1. Obtain only the metadata JSON files from the FineVideo Explorer Space's
   `metadata/` folder, following the Space and dataset terms.
2. Put those JSON files in a local folder, for example `raw_finevideo/metadata/`.
3. If you separately have an authorized local MP4 for a matching ID, place it
   in `raw_finevideo/video/<video-id>.mp4`. The importer never fetches media.

Run:

```bash
python -m tools.import_finevideo_metadata \
  --metadata-dir raw_finevideo/metadata \
  --video-dir raw_finevideo/video \
  --output data/manifests/finevideo_rights_review.csv
```

The output contains a caption assembled from title, description, storyline and
scene titles, plus the source URL and counts of scenes and Q&A annotations.

## Rights and safety gate

The fields `license`, `license_url`, `creator`, and `attribution` are
intentionally blank. A dataset-level Creative Commons statement is not enough
to establish the exact licence and attribution obligations for each individual
video. Review each source video and fill those fields from authoritative
source information before any media is used for training, publication, or
redistribution.

This output is a metadata/rights-review sheet, **not** a training manifest.
Do not pass it to `tools.audit_video_dataset` or training until the video path,
caption, licence, licence URL, creator, and attribution have all been checked.
Do not use the Space's demo videos as proof of permission to train on other
videos.

## Scope

This importer does not train a model, download media, or claim that the model
has learned video understanding. It only prepares structured annotations for
a later, separately validated data pipeline.
