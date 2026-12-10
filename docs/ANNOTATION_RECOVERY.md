# Preserve and confirm manual annotations

Do not regenerate proposals or reset the annotation interface. The audit/confirmation tools do not import or run an AI model.

## Verified current snapshot

The initial byte-preserving backup is under:

`dataset/company_smoke_v1/backups/annotation_audit_20261210_203142_045709/`

It contains SHA-256 checked copies of `annotations/progress.json`, the manifest, groups and preparation metadata, plus an audit report, all 67 missing filenames and a confirmation plan.

Current saved records: **933 drafts**. **138 images contain 215 saved boxes; 795 images have empty box lists**. All saved drafts differ from original proposals. Empty lists are preserved deletions and must never be replaced using `boxes || proposals` or another fallback.

Missing records: **67**. Of these, 52 originally had no proposals; 15 had 17 original provisional boxes. A missing record is not proof of no smoke or proof that its proposals were approved.

All 933 source identities, box boundaries and all 1,000 source image hashes passed verification. Audit does not change draft geometry, metadata, statuses or approvals.

## Browser recovery, if needed

The annotation app's source does not use localStorage, sessionStorage or IndexedDB; edits autosave to the local Python server. Chrome's Apple Events JavaScript setting blocked direct storage inspection and was left unchanged.

If you suspect a browser-only draft, keep the existing annotation tab open. Do not reload or reset it. In that tab's developer console, run the reviewed contents of `tools/browser_annotation_recovery.js`. It downloads `company_annotation_browser_recovery.json`, containing annotation-origin local/session storage and the current working boxes. It changes no browser settings, sends nothing externally, and does not modify annotations/storage.

After the download, stop the annotation server (Ctrl+C in its terminal) to prevent stale writers. Recover with:

```bash
python3 -m tools.annotation_audit recover --snapshot /absolute/path/company_annotation_browser_recovery.json
python3 -m tools.annotation_audit audit
```

The original recovery snapshot is backed up. Only missing, hash-matched valid drafts are restored as **drafts**. Existing manual boxes and deletions are never overwritten. Conflicting versions remain in the backup and report for explicit human resolution. Unsupported storage formats are preserved in the raw snapshot, not guessed or converted into labels. Any recovery invalidates the old confirmation plan; audit again.

## Bulk confirmation — only after explicit human approval

Stop the annotation server first. Use the latest audit plan; a changed source hash causes confirmation to fail safely.

To confirm only the 933 saved manual drafts:

```bash
python3 -m tools.annotation_audit confirm \
  --plan dataset/company_smoke_v1/backups/annotation_audit_20261210_203142_045709/confirmation_plan.json \
  --reviewer "YOUR NAME" --confirm-reviewed
```

This changes approval metadata only. Existing coordinates, box order and empty lists remain exactly as saved. Image state becomes Smoke for a nonempty reviewed list or No smoke for an empty reviewed list, based on the human's explicit bulk confirmation.

Add `--confirm-missing-unchanged` **only if you confirm that all 67 missing images were reviewed and their original boxes/empty lists were intentionally left unchanged**. It does not run a model. The new records explicitly document that confirmation basis rather than claiming a recovered manual draft.

Add `--confirm-groups-independent` **only if you verify all four camera/event groups are independent**. Current groups include an unknown-capture group of 48 images; filename hints alone cannot establish its independence. If uncertain, keep it unconfirmed and resolve grouping before exporting.

Every confirmation creates another byte-preserving backup and verifies that the saved manual geometry hash is unchanged. Partial confirmations cannot package the complete dataset.

## ZIP after confirmation

Once every image is approved and event groups are confirmed:

```bash
python3 -m tools.annotation_audit package --zip dataset/company_smoke_v1_YOLO.zip
```

The tool exports only confirmed boxes into whole-group train/val/test splits and creates the requested ZIP with `images/`, `labels/`, portable `data.yaml`, class names and audit manifests. Negative label files remain empty. ZIP CRC, image hashes, labels versus exact manual source boxes, and leakage-component isolation are checked before publishing the ZIP. Existing ZIPs are never overwritten.

70/20/10 is a target for indivisible groups. For all 1,000 current images, the closest group-safe counts remain 759/186/55. Do not scatter related frames to force 700/200/100. Unknown group independence still requires human verification.

No confirmation or real ZIP was created during the audit. No training, checkpoint edits or model inference occurred.

## Confirmed 933-image subset and provisional split

The owner confirmed only the 933 saved drafts. The other 67 images remain excluded; their proposals are never imported. Confirmation preserved the manual geometry hash and all 795 empty lists.

For a human-approved subset when verified independent test events are unavailable:

```bash
python3 -m tools.annotation_audit package \
  --confirmed-only --provisional-train-val \
  --zip dataset/company_smoke_v1_YOLO.zip
```

This explicit mode does not mark event groups independently verified. Whole groups remain intact, undated events stay in training, and both training and validation must contain smoke and negative images. Each partition must include a dated smoke event so training cannot rely on a single undated positive. The independent test directories stay empty and `data.yaml` uses `test: null`.

For the current confirmed subset: training has 809 images (52 smoke, 757 negative, 101 boxes); provisional validation has 124 (86 smoke, 38 negative, 114 boxes). The split has substantial class and event imbalance; it is not an independently verified evaluation set. No training has started.

On APFS, image snapshots use independent copy-on-write copies to avoid duplicating unchanged image blocks. Later edits to an exported image do not change its source image.
