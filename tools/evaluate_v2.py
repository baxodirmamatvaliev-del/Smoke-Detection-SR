# Inson tasdiqlagan V2 qutilarida ikki ishonchli modelni mahalliy solishtiradi.
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from servers.smoke_detector import ROOT, TRUSTED_MODELS
from tools.company_annotations import validate_boxes

DATASET = ROOT / 'dataset/company_smoke_v2_candidates'
OUTPUT = ROOT / 'output/model_c_v2_evaluation'
MODELS = {
    'original': ROOT.parent / 'Smoke/industrial_fire_smoke.pt',
    'finetuned': ROOT / 'output/model_c_finetune/full/weights/best.pt',
}


def overlap(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right-left) * max(0, bottom-top)
    area = lambda box: (box[2]-box[0]) * (box[3]-box[1])
    return intersection / (area(first)+area(second)-intersection) if intersection else 0


def prepare():
    images = json.loads((DATASET / 'manifest.json').read_text())
    labels = json.loads((DATASET / 'annotations/progress.json').read_text())
    assert len(images) == len(labels) == 500
    assert {row['file'] for row in images} == set(labels)
    work = OUTPUT / 'data'
    image_dir, label_dir = work / 'images/val', work / 'labels/val'
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for image in images:
        label = labels[image['file']]
        assert label['sha256'] == image['sha256']
        assert label['status'] == 'approved' and label['image_checked'] is True and label['reviewer']
        source = DATASET / 'images' / image['file']
        with source.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == image['sha256']
        boxes = validate_boxes(label['boxes'], image)
        assert all(box['approved'] for box in boxes)
        assert label['image_state'] == ('smoke' if boxes else 'no_smoke')
        destination = image_dir / image['file']
        if not destination.exists():
            destination.symlink_to(source)
        assert destination.resolve() == source.resolve()
        lines = []
        for box in boxes:
            x1, y1, x2, y2 = box['xyxy']
            lines.append('0 ' + ' '.join(f'{value:.10f}' for value in (
                (x1+x2)/2/image['width'], (y1+y2)/2/image['height'],
                (x2-x1)/image['width'], (y2-y1)/image['height'])))
        (label_dir / (Path(image['file']).stem+'.txt')).write_text('\n'.join(lines)+('\n' if lines else ''))
    config = work / 'data.yaml'
    config.write_text(f'path: {work}\ntrain: images/val\nval: images/val\nnames: {{0: smoke}}\n')
    return images, labels, config


def evaluate(name, weights, images, labels, config):
    with weights.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == TRUSTED_MODELS[weights.name][0]
    from ultralytics import YOLO
    import cv2
    import torch
    model = YOLO(str(weights))
    assert model.names == TRUSTED_MODELS[weights.name][1]
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    metrics = model.val(data=str(config), imgsz=960, conf=.15, iou=.45, classes=[0],
                        batch=4, device=device, plots=False, verbose=False,
                        project=str(OUTPUT), name=name, exist_ok=True)
    totals = dict(tp=0, fp=0, fn=0, missed_images=0, false_detection_images=0)
    times = []
    for index, image in enumerate(images):
        frame = cv2.imread(str(DATASET / 'images' / image['file']))
        if frame is None:
            raise ValueError('Cannot decode image')
        if index == 0:
            model.predict(frame, imgsz=960, conf=.15, iou=.45, classes=[0], device=device, verbose=False)
        if device == 'mps':
            torch.mps.synchronize()
        started = time.perf_counter()
        result = model.predict(frame, imgsz=960, conf=.15, iou=.45, classes=[0], device=device, verbose=False)[0]
        if device == 'mps':
            torch.mps.synchronize()
        times.append((time.perf_counter()-started)*1000)
        predictions = [box for box in result.boxes.xyxy.cpu().tolist()]
        ground = [box['xyxy'] for box in labels[image['file']]['boxes']]
        pairs = sorted(((overlap(pred, truth), p, t) for p, pred in enumerate(predictions)
                        for t, truth in enumerate(ground)), reverse=True)
        matched_pred, matched_truth = set(), set()
        for iou, p, t in pairs:
            if iou < .50:
                break
            if p not in matched_pred and t not in matched_truth:
                matched_pred.add(p)
                matched_truth.add(t)
        tp, fp, fn = len(matched_pred), len(predictions)-len(matched_pred), len(ground)-len(matched_truth)
        totals['tp'] += tp
        totals['fp'] += fp
        totals['fn'] += fn
        totals['missed_images'] += bool(fn)
        totals['false_detection_images'] += bool(fp)
        if (index+1) % 100 == 0:
            print(name, index+1, flush=True)
    precision = totals['tp']/(totals['tp']+totals['fp']) if totals['tp']+totals['fp'] else 0
    recall = totals['tp']/(totals['tp']+totals['fn']) if totals['tp']+totals['fn'] else 0
    result = dict(**totals, precision=precision, recall=recall,
                  map50=float(metrics.box.map50), map50_95=float(metrics.box.map),
                  median_inference_ms=statistics.median(times), mean_inference_ms=statistics.mean(times),
                  device=device, images=len(images))
    (OUTPUT / f'{name}.json').write_text(json.dumps(result, indent=2)+'\n')
    print(name, result, flush=True)


def main():
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',
                      YOLO_CONFIG_DIR=str(OUTPUT / 'config'), MPLCONFIGDIR=str(OUTPUT / 'matplotlib'))
    images, labels, config = prepare()
    for name, weights in MODELS.items():
        evaluate(name, weights, images, labels, config)


if __name__ == '__main__':
    main()
