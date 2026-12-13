# Smoke TCP server

Start from the project root with `./run_smoke_server.sh`. The launcher uses the project `.venv` (or `PYTHON_BIN`) and never installs dependencies or downloads weights. `--host`, `--port`, `--timeout`, `--config` and `--mock` remain supported. Defaults are `127.0.0.1:51002`, 45-second timeout and `config/smoke_detection.json`.

## Models and configuration

| Path | Purpose |
|---|---|
| `models/v1/best.pt` | Trusted V1 rollback checkpoint |
| `models/v1/last.pt` | V1 rollback/reproduction |
| `models/v2/best.pt`, `last.pt` | V2 rollback checkpoints; best is trusted |
| `models/v3/best.pt`, `last.pt` | Experimental V3 default (best); last preserved |
| `models/original/industrial_fire_smoke.pt` | Original trusted baseline |

The configuration retains image size 960, confidence 0.15 and IoU 0.45. Supported sizes are 640, 960 and 1280; device is `auto`, `cuda`, `mps` or `cpu`. Paths resolve from the project root. Each original/V1/V2/V3 best checkpoint path is bound to its expected SHA-256 and class mapping before deserialization. The default is experimental `models/v3/best.pt`; V3 has only class 0 (`smoke`).

To roll back, set `weights` to `models/v1/best.pt` or `models/v2/best.pt` and restart the local server. To use the original baseline, set `weights` to `models/original/industrial_fire_smoke.pt`. Keep rollback checkpoints unchanged. Thresholds and accuracy remain provisional pending independent evaluation.

Automatic selection prefers CUDA, then Apple MPS, then CPU. `cuda` selects the first visible CUDA device (`cuda:0`); `mps` and `cpu` explicitly select those backends. An unavailable requested accelerator uses CPU. A CUDA/MPS runtime failure reloads the same trusted model on CPU and retries. CUDA and MPS work is synchronized for latency measurement. The `cpu_fallback` field is true when acceleration is unavailable or fails; explicit CPU mode keeps it false. A lock serializes model prediction. Real inference failures return `ok:false`.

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

The project uses target-native packages in `.venv`; no Mac-specific external runtime paths are required. Training/evaluation is outside this runtime project; V3 remains experimental, and no precision/recall or accuracy claim follows from regression success.


## Linux VPS preparation

Target Python 3.12 or later with `venv` support. The pinned Linux PyTorch wheels require glibc 2.28 or newer; verify compatible wheels for the VPS architecture. Node.js 18+ is needed for company-client verification, not for serving Python inference. The service account needs read access to the checkpoint and write access to `output/`. Check target RAM, disk and latency under the intended load; this project does not establish VPS capacity.

On Ubuntu 24.04, typical OS prerequisites are:

```bash
sudo apt-get update
sudo apt-get install python3-venv libgl1 libglib2.0-0t64
```

The retained `opencv-python` wheel may require these shared libraries even without a desktop. Do not install a second OpenCV variant alongside it. Create a fresh target `.venv` and follow the CPU install commands in README.md. Linux wheels are available for the pinned [PyTorch](https://download.pytorch.org/whl/cpu/torch/) and [TorchVision](https://download.pytorch.org/whl/cpu/torchvision/) versions. The pinned [NumPy release](https://pypi.org/project/numpy/2.5.4/) requires Python 3.12+.

For CUDA, install an NVIDIA driver compatible with the selected PyTorch wheel. Use the [official installer](https://pytorch.org/get-started/locally/) to choose the CUDA index, keeping torch 2.15.0 and torchvision 0.29.2. Install that pair first, then `requirements-inference.txt`. Run `nvidia-smi` and `.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` on the VPS. CPU-only wheels cannot enable CUDA. No GPU is required for CPU mode.

Transfer the runtime source, configuration, requirements and launcher. Also transfer `models/v3/best.pt` and the preserved rollback models; these ignored assets will not arrive through a source-only Git checkout. Company clients and regression samples are only needed for validation. Do not transfer `.venv`, local caches, historical outputs or the offline dataset backup. Verify model integrity and class mapping before serving:

```bash
.venv/bin/python -m pip check
.venv/bin/python -c "from servers.smoke_detector import DetectionSettings, SmokeDetector; d = SmokeDetector(DetectionSettings.from_file('config/smoke_detection.json')); print(d.weights, d.device, d.model.names)"
```

V3's expected SHA-256 is `5d34c61050a8fb835da9ffa4d62f1a6dc948e7da16bf9faa4a34869032fc487b`. An incorrect or missing file prevents startup. V3's class mapping must be `{0: 'smoke'}`. V1/V2 best checkpoints remain trusted rollback options.

Launch as a non-root account from any working directory:

```bash
/srv/smoke-detection-server/run_smoke_server.sh
# For authorized company-network access:
/srv/smoke-detection-server/run_smoke_server.sh --host 0.0.0.0 --port 51002
# For a different existing Python environment:
PYTHON_BIN=/opt/smoke-venv/bin/python /srv/smoke-detection-server/run_smoke_server.sh
```

The protocol is plain TCP with no built-in authentication or TLS. Keep the loopback default or restrict port 51002 to the company network through the VPS firewall/private network. Binding `0.0.0.0` changes the listen address, not the frame/JSON protocol.

A minimal systemd service can use the following configuration after the target paths and account have been provisioned. This is a template, not an installed service:

```ini
[Unit]
Description=Experimental V3 Smoke TCP Server
After=network.target

[Service]
Type=simple
User=smoke
WorkingDirectory=/srv/smoke-detection-server
ExecStart=/srv/smoke-detection-server/run_smoke_server.sh --host 127.0.0.1 --port 51002
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Run the runtime tests and original Node.js client on the target before enabling the service. GPU selection/fallback has unit coverage; native CUDA inference and Linux execution require target validation. A single locked model processes inference sequentially. PNG annotations accumulate in `output/server_annotations/`; provide storage and a retention policy. No production latency, throughput or accuracy guarantee is established. V3 remains experimental, including its false positive on `101.jpg`.
