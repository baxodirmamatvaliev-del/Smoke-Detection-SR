# Smoke Detection Server

TCP smoke detection with trusted local checkpoints. The default model is experimental V3; V1/V2 checkpoints remain available for rollback.

```text
client/       Original company clients
config/       Active detection settings
models/       original/, v1/, v2/, v3/ checkpoints
samples/      Original client sample and smoke regression image
servers/      TCP server and detector
tests/       Protocol and real-inference regression tests
docs/        Server operation and protocol
output/      Generated annotations and runtime cache only
```

## Run

```bash
./run_smoke_server.sh
# Protocol-only mode:
./run_smoke_server.sh --mock
```

The server listens on `127.0.0.1:51002`. Settings in `config/smoke_detection.json` select experimental V3, confidence `0.15`, image size `960`, IoU `0.45`, and saved smoke annotations. Checkpoint hashes are checked before loading. TCP framing and company clients are unchanged. See [server details](docs/SMOKE_SERVER.md).

The launcher reuses `/usr/local/bin/python3`, `/private/tmp/smoke-comparison-runtime`, Python 3.14 site-packages, and `../Smoke/.venv/lib/python3.14/site-packages`. These existing external dependencies must remain available. The four direct inference dependencies in `requirements-inference.txt` are all used. Nothing installs or downloads automatically.

## Tests

Run with the launcher's existing runtime and local loopback access:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="/private/tmp/smoke-comparison-runtime:/Library/Frameworks/Python.framework/Versions/3.14/lib/python3.14/site-packages:$PWD/../Smoke/.venv/lib/python3.14/site-packages:$PWD" \
RUN_MODEL_TESTS=1 /usr/local/bin/python3 -S -m unittest discover -s tests -v
```

Real-model checks require local checkpoints, samples and Node.js. They explicitly skip without `RUN_MODEL_TESTS=1`. Test annotations use temporary directories and are removed automatically.

## Offline backup

Training, datasets, manual annotations, review/comparison tools, historical outputs and their tests/docs are outside this project:

`/Users/user/Desktop/Smoke-Detection-Server-backup-20261213/project/`

The sibling backup includes the original source layout, uncommitted work, checkpoint copies and a verified file manifest. Its README describes restoration. Use that backup when resuming offline workflows; do not recreate their folders here. V1/V2/V3 `best.pt` and `last.pt` remain under `models/`. Original client and sample files are unchanged.

V3 remains experimental; regression checks do not establish detection accuracy. No retraining, TCP changes, external deployment, automatic commits or pushes are performed.
