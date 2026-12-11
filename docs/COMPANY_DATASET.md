# Company smoke dataset

Launch from the project root:

```bash
python3 -m tools.company_annotations
```

Open **http://127.0.0.1:51410**. The annotation interface uses only standard-library Python and browser JavaScript; no build or model runtime is required for reviewing.

The prepared dataset is `dataset/company_smoke_v1/`. `C.zip`, `C1.zip`, and the original trusted Model C checkpoint remain unchanged. Data and annotations are ignored by Git.

## Preparation

All 3,175 exact-unique images were decoded, scored with hash-verified Model C at 960/confidence=0.10/IoU=0.45, and inspected for sharpness, brightness, and saturation. Model scores, box area and image statistics are selection hints, not human smoke labels or proof of image quality.

The initial sample contains 1,000 exact-unique images, preferring visual components, direct dissimilarity, capture-time variation and higher image quality within each sampling stratum. Category quotas are not forced. Some near-duplicate frames remain because the source has limited visual variety; they are explicitly identified and grouped. Do not call this 1,000 independent scenes.

- `inventory.json`: unique hashes, original archive members, preview features and grouping hints.
- `near_duplicate_pairs.json`: linked original-frame hashes. Connected components can include gradual visual changes.
- `quality.json`: all unique images' sharpness, dark/saturated pixel fractions and ranking scores. No brightness/area mask discards faint or large smoke.
- `screening.json`: provisional predictions for every unique source image; explicitly unconfirmed.
- `manifest.json`: selected source hashes, dimensions, candidate tags, provisional smoke boxes and conservative leakage groups.
- `provenance.json`, `selection.json`, `REPORT.md`: counts, settings, hashes and limitations.

Camera and capture-date hints come from filenames. Near-duplicate connections are merged across archives, then related capture-day frames are grouped across cameras. Unknown dates stay in a conservative shared group. These identities must be checked by a human before export; do not confirm unknown independence blindly.

## Annotation

1. Enter a reviewer name. Compare the original with editable bright-blue **SMOKE** boxes; open the full-size original for faint/distant details.
2. Select a box and edit coordinates or choose Redraw selected box and drag its replacement. Delete false boxes. Draw missing boxes or add a coordinate box.
3. Each changed or new box is **unapproved**. Approve each correct box, or explicitly approve all after inspection.
4. Choose Smoke, No smoke or Uncertain. Negative images must have every provisional box deleted. Optional human-reviewed attributes cover clear/faint/distant/small smoke and floor/person/equipment/reflection/lights/fire-without-smoke negatives.
5. Draft edits autosave after a short pause and before navigation. Drafts are **not** ground truth. Editing an approved image revokes approval until it is explicitly approved again.
6. Check the complete-image review checkbox, then click Save human annotation. Smoke approval requires at least one approved box; negatives require no boxes. Uncertain images never export.

Progress lives in `annotations/progress.json`; counts and human class balance update in `annotation_progress.json`. Reviewer, revision, source hash and save timestamp are recorded. Stale edits are rejected. No provisional predictions are automatically approved.

## YOLO export and leakage-safe splits

Confirm event/camera independence for the relevant leakage groups after reviewing source metadata. Export requires at least three independent confirmed groups among the approved images.

Click **Export approved YOLO · 70/20/10**. The export includes:

- `images/train`, `images/val`, `images/test` and matching YOLO `labels/` directories.
- Class `0 = smoke`; positive lines use normalized `class x_center y_center width height`.
- Empty `.txt` files for human-confirmed negative images.
- Only approved images; drafts, uncertain and unreviewed images are excluded.
- `data.yaml`, `classes.txt`, `export_manifest.json` and `split_report.json`.

Whole groups target **70% train / 20% validation / 10% test**. Related frames are never scattered to force exact percentages. With only four uneven groups, exact ratios may be impossible; the export reports achieved counts/ratios. A later export with more approvals can rebalance whole groups: choose and freeze one final export before any training, and never mix files across export versions.

Exports are new snapshots under `exports/`; source images and previous exports are preserved. Incomplete exports remain marked `.pending_*`. No training is started. Human labels and group verification are pending, so no training-ready export has been manufactured.

## Reproducibility

In an environment with the existing inference dependencies:

```bash
python3 -m tools.prepare_company_dataset all --dataset dataset/company_smoke_v2 --count 1000
```

The preparation command refuses to overwrite an existing dataset. Stages `inventory`, `screen`, `quality`, `select` can be run separately. Only screening needs the model runtime; review/export remain standard-library operations.

## Owner-confirmed subset export

Only 933 manually reviewed records were confirmed: 138 smoke images, 795 negatives, 215 boxes. The 67 images without saved records are excluded. For an approved subset and provisional train/validation only, use the explicit `--confirmed-only --provisional-train-val` packaging mode documented in `ANNOTATION_RECOVERY.md`. It keeps whole groups intact and leaves test empty; it does not bypass verification to claim an independent test set.
## V2 candidate review

The separate `dataset/company_smoke_v2_candidates/` set contains up to 500 unused frames from training-related capture groups. Automatic boxes from original and fine-tuned Model C are proposals only. The validation group is excluded. Review one large image at a time in the existing editor:

```bash
python3 -m tools.company_annotations --dataset dataset/company_smoke_v2_candidates --port 51410
```

Open `http://127.0.0.1:51410/`. Draw, edit, delete and approve boxes, choose the image state, and save a named human review. Drafts autosave to the V2 directory. V2 export is disabled until approved annotations are deliberately merged with a leakage-safe training plan. The 933 V1 confirmed annotations remain separate.
