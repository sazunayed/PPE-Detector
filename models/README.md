# Model weights go here

By default `config.yaml` points at `models/yolov8n.pt`. Two ways to get a model:

1. **Zero setup:** just run the app. `ultralytics` will auto-download the
   pretrained COCO `yolov8n.pt` the first time it's referenced by name. This
   detects `person` (and 79 other COCO classes) but not helmet/vest — fine
   for testing the pipeline end-to-end.

2. **Real PPE detection:** train/fine-tune on a PPE dataset (e.g. from
   Roboflow Universe) and drop the resulting `best.pt` here, then update
   `weights_path` in `config.yaml` to point at it. See the main README for
   the training command.
