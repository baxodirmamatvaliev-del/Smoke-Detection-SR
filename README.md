# Smoke Detection Server

Portable TCP smoke inference with experimental V3. V1/V2 checkpoints remain available for rollback. Default settings stay at confidence **0.15**, image size **960**, IoU **0.45**, TCP **51002**.

```text
client/       Original company clients
config/       Detection settings
models/       original/, v1/, v2/, v3/ checkpoints
samples/      Original company sample and smoke regression image
servers/      TCP server and detector
tests/        Protocol and real-inference regression tests
docs/         Operation and Linux deployment instructions
output/       Generated annotations and runtime cache only
```

## Environment

Use Python **3.12+** and create the virtual environment on the target machine. Never copy a Mac virtual environment to Linux. No external project, framework site-packages or temporary runtime path is required.

For a Linux CPU VPS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-inference.txt
.venv/bin/python -m pip check
```

On Apple Silicon, create `.venv` and install `requirements-inference.txt` directly. For NVIDIA CUDA, install the pinned torch/torchvision pair from a compatible CUDA wheel index before installing the remaining requirements. See [deployment details](docs/SMOKE_SERVER.md#linux-vps-preparation) and the [official PyTorch installer](https://pytorch.org/get-started/locally/).

The five pinned packages are PyTorch, TorchVision, Ultralytics, NumPy and OpenCV. TorchVision was already an inference dependency; pinning it keeps the binary/model runtime consistent. Pip resolves their transitive dependencies. Startup never installs packages or downloads checkpoints.

## Run

```bash
./run_smoke_server.sh
./run_smoke_server.sh --mock
```

The launcher uses `.venv/bin/python`; `PYTHON_BIN=/path/to/other/venv/bin/python` selects another environment. Arguments pass through unchanged, and launching from another directory is supported. The default listener remains `127.0.0.1:51002`.

Device selection is **CUDA → Apple MPS → CPU**. The config accepts `auto`, `cuda` (first visible GPU), `mps`, or `cpu`. Accelerator errors retry on CPU. All model paths resolve relative to this project, and each accepted checkpoint is hash-checked before deserialization. The original Node.js client and TCP framing are unchanged.

## Verify

With local loopback access, Node.js and the preserved models/samples:

```bash
PYTHONDONTWRITEBYTECODE=1 RUN_MODEL_TESTS=1 .venv/bin/python -m unittest discover -s tests -v
node client/odette_fire_server.js 51002 127.0.0.1 samples/smoke.jpg samples/101.jpg
```

Without `RUN_MODEL_TESTS=1`, real-model tests explicitly skip. Tests remove their temporary annotations. `101.jpg` is a known false-positive example for experimental V3 at the current threshold; protocol success does not establish detection accuracy.

## Offline backup

The local sibling backup `../Smoke-Detection-Server-backup-20261213/project/` preserves datasets, human annotations, training/review/evaluation tools and historical outputs. It is not a server dependency and need not be transferred to a VPS. Its README explains restoration. Do not recreate those workflows here.

Model weights, company clients and samples are ignored by Git: copy the required assets separately when preparing a target machine. Keep all V1/V2/V3 checkpoint files unchanged. No retraining, external deployment, automatic commits or pushes are performed by this project.
