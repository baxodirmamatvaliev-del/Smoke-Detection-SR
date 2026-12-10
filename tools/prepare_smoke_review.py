# Saqlangan bir xil model qutilarini confidence bo'yicha qayta ko'rsatadi; yangi ground truth yaratmaydi.
from dataclasses import replace
import json

from servers.smoke_detector import DetectionSettings, ROOT, SmokeDetector, select_smoke_detections
from tools.smoke_review import OUTPUT, ReviewStore, THRESHOLDS, threshold_summary


def main():
    import cv2
    import numpy as np
    store = ReviewStore()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    detector = object.__new__(SmokeDetector)
    detector.cv2, detector.np = cv2, np
    panels = OUTPUT / 'threshold_panels'
    panels.mkdir(exist_ok=True)
    records = []
    for row in store.images:
        image = cv2.imread(str(ROOT / 'output/model_comparison/images' / row['file']))
        if image is None:
            raise ValueError('Could not decode review image')
        tiles = []
        for threshold in THRESHOLDS:
            detector.settings = replace(DetectionSettings(), confidence=threshold,
                                        annotation_directory=f'output/smoke_false_positive_review/threshold_{threshold:.2f}')
            detections = select_smoke_detections(row['detections'], threshold)
            path, padding = detector.save_annotation(image, detections)
            records.append(dict(file=row['file'], threshold=threshold, annotated_image=path,
                                annotation_padding_top=padding, detections=detections))
            preview = cv2.imread(str(ROOT / path))
            preview = cv2.resize(preview, (960, 560))
            title = np.full((45, 960, 3), 255, dtype=np.uint8)
            cv2.putText(title, f'conf={threshold:.2f} | {len(detections)} proposals | human review pending',
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .75, (30, 40, 50), 2)
            tiles.append(np.vstack((title, preview)))
        panel = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
        if not cv2.imwrite(str(panels / row['file']), panel):
            raise OSError('Could not save threshold panel')
    (OUTPUT / 'threshold_predictions.json').write_text(json.dumps(records, indent=2) + '\n')
    summary = threshold_summary(store.images)
    (OUTPUT / 'threshold_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    candidates = []
    for row in store.images:
        suggestions = []
        if row['file'].startswith(('002_', '007_', '012_', '016_', '023_', '035_', '041_', '044_', '050_', '059_')):
            suggestions.append('Inspect stationary equipment/background and floor/reflection boxes; suspected false-positive regions')
        if row['file'].startswith(('005_', '013_', '014_', '018_', '030_', '033_', '034_', '039_', '045_', '046_', '051_', '060_')):
            suggestions.append('Inspect visible plume-like regions, including faint/large smoke candidates and missed extents')
        candidates.append(dict(file=row['file'], human_confirmed=False, assistant_visual_notes=suggestions,
                               decisions=None, ground_truth_boxes=None))
    (OUTPUT / 'review_candidates.json').write_text(json.dumps(candidates, indent=2) + '\n')
    lines = ['# Smoke false-positive review', '',
             'All 60 existing 960-resolution annotations were visually inspected. Suggestions are agent observations, NOT human labels.',
             'No production thresholds changed. Confidence remains 0.20, default imgsz remains 640, IoU remains 0.45.', '',
             '| Threshold | Proposal boxes | Images with proposals |', '|---|---:|---:|']
    for result in summary:
        lines.append(f'| {result["threshold"]:.2f} | {result["boxes"]} | {result["images"]}/60 |')
    lines += ['', 'Thresholds replay identical saved post-NMS boxes. They do not rerun inference or provide new latency measurements.',
              'Before: output/model_c_integration/annotations_960/. After: threshold_*/ with shared smoke selection and larger labels/4-pixel #00BFFF borders.',
              'threshold_panels/ contains all four thresholds on the same original pixels. The 0.20 replay retains every baseline box.',
              'Repeated right-side floor/background boxes appear in 002/007/012/016/023/035/041/044/050; 059 has a stationary equipment/background proposal at confidence 0.50002.',
              '013 and 051 have visible plume-like regions; 018/033/039 illustrate why faint or large-region exclusions require review. None is preconfirmed as smoke.', '',
              '## Filtering assessment', '',
              '- Confidence: fewer proposals at higher cutoffs, but may discard faint smoke; no cutoff is selected without human confirmation.',
              '- Large-area or aspect-ratio cutoffs: rejected for production; large smoke can be genuine. No artificial box shrinking.',
              '- Floor/person/reflection masks: rejected for production; smoke can overlap these surfaces and people.',
              '- Person overlap: cannot be verified using Model C, whose classes are smoke/fire; no separate person model is introduced.',
              '- Temporal/static-box checks: promising for recurring background proposals, but a single-image request lacks verified per-camera sequences; stationary smoke must not be blindly suppressed.',
              '- Crop/tile/consistency filters: pending calibration and final labels; not enabled, as crop context can add false positives or suppress diffuse smoke.',
              '- Box precision: retain native model coordinates and clamp image bounds only. A detection checkpoint provides no smoke mask for defensible segmentation-based tightening.', '',
              '## Human review', '',
              'Launch: `python3 -m tools.smoke_review`, then open http://127.0.0.1:51400.',
              'Mark every box True Smoke / False Positive / Uncertain; choose floor/reflection/person/equipment/background/other for false positives.',
              'Draw missed/corrected smoke boxes on the original or enter coordinates. Check the original and enter reviewer name before saving.',
              'Only explicit save actions create human_labels.json. Uncertain reviews remain unresolved. No predictions are copied into ground truth automatically.',
              'Use a separate final test set after calibration. Precision/recall/F1 and claims of reduced FP/FN remain pending.', '']
    (OUTPUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
