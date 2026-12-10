# Local smoke review

Run from the project root:

```bash
python3 -m tools.smoke_review
```

Open **http://127.0.0.1:51400**. Use `--port 51401` for another loopback port.
The review app uses Python standard libraries and browser JavaScript, with no build step or external services.

1. Enter your reviewer name and select an image. Original and smoke proposals appear side by side.
2. Mark **every** proposed box True Smoke, False Positive or Uncertain. For false positives choose floor, reflection, person, equipment, background or other.
3. Check faint and large smoke on the original. Drag to add missed/corrected boxes, or enter original-pixel coordinates. Remove an incorrect manual box with its Remove button.
4. Confirm you checked the original, then click **Save human review locally**. Uncertain decisions remain unresolved. Reloading restores saved decisions and missed boxes.
5. Preview thresholds 0.20/0.30/0.40/0.50; hidden proposals still require review. These controls do not change production settings.

Labels save in `output/smoke_false_positive_review/human_labels.json`, only after an explicit save.
Records include reviewer, timestamp, image hash, prediction hash, revision, per-box decisions and manually added boxes.
Concurrent edits to the same image are rejected rather than silently overwritten. No model prediction is automatically confirmed.
The app is bound to 127.0.0.1 and does not serve arbitrary local files or accept cross-origin writes.

The set is for calibration review, not an independent final accuracy test. Related camera/scene/time groups must stay together.
All accuracy metrics and production threshold changes remain pending confirmed labels and a separate final set.

`output/smoke_false_positive_review/REPORT.md` records visual observations, risks of geometry/person/floor filters and threshold proposal counts.
`threshold_panels/` compares all four thresholds on the same images, with brighter 4-pixel blue borders and larger labels.
To regenerate review panels in an inference environment with OpenCV/numpy:

```bash
python3 -m tools.prepare_smoke_review
```

This replays stored post-NMS detections, without running or changing the model. Original images and annotations are preserved.
Blue boxes retain native model extents; this detection checkpoint supplies no segmentation mask for automatic tightening.
Production remains 640/confidence=0.20/IoU=0.45. TCP and annotations share the same confidence filter.

Historical threshold panels and unused overlays were archived during safe cleanup. Original review images, 960 previews, raw predictions and human-label records remain in place. See `PROJECT_CLEANUP.md` to restore archived panels without changing annotations.
