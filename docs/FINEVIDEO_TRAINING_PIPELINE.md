# Building a FineVideo training manifest

This is the second stage after metadata import and manual per-video rights review.

1. Use the metadata importer to create a review CSV.
2. Verify each video's actual licence, licence URL, creator, attribution, and
   source URL. Never assume the dataset-level label proves the rights for every
   individual video.
3. Run `tools.audit_video_dataset` to verify local media integrity and
   provenance fields.
4. Extract frames into folders named for each source ID, using the same
   sanitized naming convention as `tools.prepare_videos`.
5. Build a training JSONL:

```bash
python -m tools.build_finevideo_training_manifest \
  --audited-csv runs/audited_video_manifest.csv \
  --frames-root data/videos \
  --output data/manifests/finevideo_train.jsonl
```

The builder blocks missing rights fields, unreadable media, absent video files,
missing frame folders, and clips with fewer than two frames. The resulting
JSONL is a candidate manifest only. Validate it, split by source clip into
train and validation sets, and run foundation preflight before training.

No media is downloaded by these tools. Do not use sample/demo content unless
its exact source licence and terms have been checked. This pipeline does not
make any legal determination; human review remains required.
