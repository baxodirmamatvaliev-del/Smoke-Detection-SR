# Safe project cleanup

The cleanup removed only known generated artifacts after reference checks and a SHA-256 verified recovery backup. It did not delete original archives, selected dataset images, human annotations, earlier recovery backups, checkpoints, company client files, or the Desktop YOLO ZIP.

## Preserved functionality

- TCP server, framing/client compatibility, mock mode, Model C, settings and all four pinned inference dependencies.
- Current dataset annotation UI, drafts/approvals, browser recovery and confirmed YOLO export tools.
- All regression tests. Real-model tests use the existing local runtime; no packages are changed by cleanup.
- The older 60-image review UI remains usable: original images, source manifests, saved predictions and 960-resolution previews are retained.
- Historical comparison/benchmark scripts remain because they are referenced by tests, preparation code, the old review handler, or documented reproduction commands.
- Git object storage, refs and history are unchanged. Git reported an old temporary pack, but repository internals were retained rather than pruned.

## Archived generated artifacts

The old 640/1280 raster overlays, threshold overlays/panels, old side-by-side comparison renders, unused integration-test images, browser test screenshots/logs, Python bytecode caches and a superseded export snapshot were archived. Raw metrics, prediction JSON, source provenance, reports and any human-label JSON are retained.

The backup deduplicates identical files by SHA-256 and uses independent APFS copy-on-write copies. Unshared archived PNG blobs are losslessly XZ-compressed after decompression/hash verification. Each original filename, hash, byte length and mode is recorded in the backup manifest.

The exact deleted-file list, protected-file hashes, measured disk-space change and verification results are in the ignored cleanup report under `output/project_cleanup/`. Logical file sizes and actual free-space recovery differ because APFS shares data blocks and the recovery backup intentionally preserves every archived byte.

## Restore archived files

From the project root:

```bash
python3 -m tools.project_cleanup restore \
  --backup dataset/company_smoke_v1/backups/cleanup_20261210T120310_285419Z
```

This restores deleted artifacts without overwriting newer source files. Every restored file is hash checked. Use `--include-source --overwrite` only when deliberately rolling source files back to their pre-cleanup snapshot.

A standalone recovery-tool copy is also included in the backup. If the project tool is unavailable, run that copy with `--root /absolute/path/to/Smoke-Detection-Server` and the same `restore --backup ...` arguments. Existing original/manual annotation files are never cleanup deletion candidates.

The retained 960 previews and live review data need no restoration. Archived historical previews can be restored exactly or regenerated using their existing analysis commands; no human annotations need to be regenerated.
