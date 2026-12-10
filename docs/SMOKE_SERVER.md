# Model C smoke TCP server

Run in a Python environment with the inference dependencies in `requirements-inference.txt`:

```bash
python3 -m servers.smoke_server
```

Default address: `127.0.0.1:51002`. `--host`, `--port`, `--timeout` and `--config` are configurable.
`--mock` retains the dependency-free protocol test mode and explicitly marks responses as mock.
No dependencies or model weights are installed/downloaded by the server.

`config/smoke_detection.json` controls weights, image size (640/960/1280), confidence, IoU,
device (`auto`/`mps`/`cpu`), annotation saving and output directory. Relative paths resolve
from the project root. Only the existing hash-verified Model C is accepted; pointing at an
untrusted checkpoint fails before deserialization. The default original weight remains in
`../Smoke/industrial_fire_smoke.pt`; a byte-identical local copy can be configured.

The baseline stays **640 / confidence 0.20 / IoU 0.45**, full-frame FP32, smoke class only.
Larger sizes are experimental; thresholds and tiled inference have not been optimized
without confirmed human labels. Native model boxes are clamped to the image bounds,
not padded or artificially shrunk. Their localization accuracy remains unverified.

MPS is preferred when available. Unavailable MPS uses CPU. A runtime MPS failure reloads
the same trusted model on CPU and retries; subsequent requests remain on CPU. The shared
model is locked during prediction to avoid concurrent Ultralytics predictor state changes.
Real inference failures return `ok:false`, never successful mock predictions.

## Protocol and annotations

UTF-8 JSON framing remains `#####` + JSON + `$$$$$`. Byte-array images, `kind:fire` and
`kind:smoke`, UID/filename/camera/lane preservation, sequential keep-alive, fragmentation,
limits and socket timeouts retain the existing protocol. The unmodified Node.js client works:

```bash
node client/odette_fire_server.js 51002 127.0.0.1 samples/101.jpg
```

Successful AI responses retain `ok`, `uid`, `fname`, `camera_index`, `lane_index`, `result`,
`fire`, `smoke`, `width`, `height`, `model` and `detections`. `result` is `smoke_detected` or
`no_smoke_detected`; `fire` stays false because fire is not evaluated. Detections contain
`class_id:0`, `class_name:smoke`, confidence in [0,1] and original-pixel `xyxy` boxes.
Additional fields identify actual device, CPU fallback, prediction latency and saved annotation.
A no-detection response is not proof of smoke absence.

Annotations are separate uniquely named lossless PNGs under `output/`, with **#00BFFF**
smoke boxes and `SMOKE 75%` style labels. No fire boxes or no-detection boxes are drawn.
A 48-pixel top margin is added when necessary to keep labels above top-edge boxes;
`annotation_padding_top` records it. JSON dimensions and boxes always refer to the original.
Annotation filenames never use request-controlled filesystem paths. Originals are read only.

## Verification and pending evaluation

```bash
RUN_MODEL_TESTS=1 python3 -m unittest discover -s tests -v
python3 tools/benchmark_smoke_server.py --rounds 3
```

Real-model tests require the trusted local checkpoint, inference dependencies, Node.js and
local sample images. Without `RUN_MODEL_TESTS=1`, dependency-free tests run and real-model
tests explicitly skip. Benchmarks create a new output directory and refuse to overwrite one;
use `--output output/another_run` for a subsequent run.

The size benchmark uses the same 60 deduplicated images, three warmups per size and three
measured passes. Timings include preprocessing, inference, NMS and synchronization, excluding
decode, annotation, queue wait and TCP. It is not a simultaneous-client capacity measurement.
The first real request also pays lazy model/device initialization; see
`output/tcp_model_c_validation.json` for measured request and local client timings.

See `output/model_c_integration/REPORT.md` and its blank `ground_truth_pending.json`.
Clean source images and contact sheets remain under `output/model_comparison/`.
Human reviewers must confirm all smoke boxes and negatives, mark faint/distant/small cases,
and identify camera/scene/time groups. Related frames must stay in one split. Use calibration
groups for settings selection, freeze the choice, then evaluate once on separate final groups.
Precision/recall/F1 and FP/FN remain unmeasured. More proposals or higher confidence do not
establish accuracy improvements. No tiling, training or automatic ground truth is enabled.
