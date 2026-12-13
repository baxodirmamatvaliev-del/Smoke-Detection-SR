# Smoke TCP server

Start from the project root with `./run_smoke_server.sh`. The launcher reuses the existing external runtime and never installs dependencies or downloads weights. `--host`, `--port`, `--timeout`, `--config` and `--mock` remain supported. Defaults are `127.0.0.1:51002`, 45-second timeout and `config/smoke_detection.json`.

## Models and configuration

| Path | Purpose |
|---|---|
| `models/v1/best.pt` | Trusted V1 rollback checkpoint |
| `models/v1/last.pt` | V1 rollback/reproduction |
| `models/v2/best.pt`, `last.pt` | V2 rollback checkpoints; best is trusted |
| `models/v3/best.pt`, `last.pt` | Experimental V3 default (best); last preserved |
| `models/original/industrial_fire_smoke.pt` | Original trusted baseline |

The configuration retains image size 960, confidence 0.15 and IoU 0.45. Supported sizes are 640, 960 and 1280; device is `auto`, `mps` or `cpu`. Paths resolve from the project root. Each original/V1/V2/V3 best checkpoint path is bound to its expected SHA-256 and class mapping before deserialization. The default is experimental `models/v3/best.pt`; V3 has only class 0 (`smoke`).

To roll back, set `weights` to `models/v1/best.pt` or `models/v2/best.pt` and restart the local server. To use the original baseline, set `weights` to `models/original/industrial_fire_smoke.pt`. Keep rollback checkpoints unchanged. Thresholds and accuracy remain provisional pending independent evaluation.

The server prefers MPS and falls back to CPU when unavailable. An MPS runtime failure reloads the same trusted model on CPU and retries. A lock serializes model prediction. Real inference failures return `ok:false`.

## TCP protocol

UTF-8 JSON framing is `#####` + JSON + `$$$$$`. Requests contain a byte-array JPEG/PNG, `kind:fire` or `kind:smoke`, `uid`, `fname`, `camera_index` and `lane_index`. Sequential keep-alive, fragmented frames, size limits, timeouts and escaping retain existing behavior.

```bash
node client/odette_fire_server.js 51002 127.0.0.1 samples/101.jpg
```

Responses retain `ok`, request identifiers, `result`, `fire`, `smoke`, `width`, `height`, `model` and `detections`. `model` remains the checkpoint basename (`best.pt` for V3, V1 and V2). Real detection results are `smoke_detected` or `no_smoke_detected`; `fire` remains false. Detections contain class 0, `class_name:smoke`, confidence and original-pixel `xyxy` coordinates. No proposal is not proof of smoke absence.

Additional response fields identify device, CPU fallback, inference latency and saved annotation. `--mock` returns explicit mock results without performing inference.

## Generated files

Annotations are separate uniquely named PNGs in `output/server_annotations/`, with #00BFFF smoke boxes. Labels use `SMOKE 75%` formatting. No fire or subthreshold box is drawn. Native boxes are clamped to image bounds without artificial shrinking. A 48-pixel top margin is added when needed; `annotation_padding_top` records it. Originals are never modified.

Library settings and caches stay in `output/inference_runtime/`. Tests create temporary directories under `output/` and remove them automatically. Historical annotations, comparison results and offline tools are in the external backup named in README.md.

## Verification

Use the regression command in README.md. It covers framing, malformed requests, keep-alive, the original Node client, model trust, CPU fallback, annotation rendering, and the active V3 configuration and V1/V2 rollback loading. Real-inference tests explicitly skip unless `RUN_MODEL_TESTS=1`.

The project depends on the existing local runtime paths listed in README.md. The temporary inference runtime must survive local maintenance. Training/evaluation is outside this runtime project; V3 remains experimental, and no precision/recall or accuracy claim follows from regression success.
