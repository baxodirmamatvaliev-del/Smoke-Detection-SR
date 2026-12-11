# Smoke Detection Server

A local TCP smoke server and company-dataset annotation workflow. Model C is loaded only after its trusted SHA-256 is checked. Inference and dataset preparation do not start training.

## Working entry points

Run commands from this project root in the existing environment matching `requirements-inference.txt`:

```bash
./run_smoke_server.sh
python3 -m tools.company_annotations
```

The TCP server defaults to `127.0.0.1:51002`; the local annotation interface defaults to `http://127.0.0.1:51410`. `--mock` runs protocol-only server checks without inference dependencies. Annotation, recovery and export tools use Python standard libraries; preparing images and running Model C require the inference environment.

See [server configuration](docs/SMOKE_SERVER.md), [dataset workflow](docs/COMPANY_DATASET.md), and [annotation recovery/export](docs/ANNOTATION_RECOVERY.md). The independent test set remains empty until verified test data exists.

## Project map

```text
servers/                   TCP framing and trusted Model C inference
config/                    Detection settings
client/                    Confidential company clients; ignored by Git
models/                    Local checkpoint files; ignored by Git
samples/                   Original local samples; ignored by Git
dataset/                   Original archives, selected images, manual records,
                           final export snapshots and recovery backups; ignored
output/                    Benchmark metadata, active review fixtures and diagnostics;
                           ignored by Git
tools/                     Preparation, local annotation, audit/export, cleanup,
                           and historical comparison/review commands
tests/                     Protocol, inference, annotation, export and recovery checks
docs/                      Operating instructions and workflow references
```

The demo configuration selects the fine-tuned Model C checkpoint at `output/model_c_finetune/full/weights/best.pt` with confidence 0.15, image size 960 and IoU 0.45. The original `../Smoke/industrial_fire_smoke.pt` remains a rollback option. This threshold is provisional until independent testing. No packages or checkpoints are installed, downloaded or removed automatically.

## Regression checks

With the existing inference environment and trusted local checkpoint:

```bash
PYTHONDONTWRITEBYTECODE=1 RUN_MODEL_TESTS=1 python3 -m unittest discover -s tests -v
```

Without `RUN_MODEL_TESTS=1`, real-inference tests explicitly skip. Local tests may bind loopback ports. Confidential client scripts are preserved and are not test-discovery targets.

## Cleanup and recovery

[Cleanup notes](docs/PROJECT_CLEANUP.md) explain preserved assets and recovery. Obsolete raster previews and the superseded export are archived in a hash-verified recovery backup; current review fixtures and raw benchmark results remain available. Historical analysis tools are retained because current tools/tests still import them.

Datasets, checkpoints, annotations, outputs, caches and company client code stay excluded from Git. Commits and pushes remain manual.
