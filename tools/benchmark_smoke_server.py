# Model C o'lchamlari tezligini o'lchaydi; tasdiqlanmagan labeldan accuracy hisoblamaydi.
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from servers.smoke_detector import DetectionSettings, MODEL_SHA256, SmokeDetector


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


# Bir xil rasmlar, FP32, full-frame va warmup bilan uch o'lchamni solishtiradi.
def benchmark(images_directory, output, rounds):
    import cv2
    if not output.is_relative_to((ROOT / 'output').resolve()):
        raise ValueError('Benchmark output must be under output/')
    if rounds < 1:
        raise ValueError('rounds must be positive')
    output.mkdir(parents=True, exist_ok=False)
    files = sorted(images_directory.glob('*.jpg'))
    if not files:
        raise ValueError('No JPEG images found')
    images = {path.name: cv2.imread(str(path)) for path in files}
    if any(image is None for image in images.values()):
        raise ValueError('Image decoding failed')
    labels = dict(confirmed=False, images_directory=str(images_directory), instructions='Assign camera/scene/time group before splitting calibration and final test; keep related frames together.', images=[
        dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             status='unreviewed', reviewer=None, group=None, split=None,
             smoke_present=None, smoke_boxes_xyxy=[], faint=None, distant=None, small=None, notes='')
        for path in files])
    save_json(output / 'ground_truth_pending.json', labels)
    summary = {}
    for size in (640, 960, 1280):
        settings = replace(DetectionSettings(), imgsz=size, save_annotations=False,
                           annotation_directory=str((output / f'annotations_{size}').relative_to(ROOT)))
        detector = SmokeDetector(settings)
        for _ in range(3):
            detector.predict(next(iter(images.values())).copy())
        records = []
        for round_index in range(rounds):
            # Takroriy o'lchashda rasm tartibi aylantiriladi; render vaqtga kiritilmaydi.
            names = list(images)
            shift = round_index * 17 % len(names)
            names = names[shift:] + names[:shift]
            for filename in names:
                result = detector.predict(images[filename].copy())
                if round_index == 0:
                    path, padding = detector.save_annotation(images[filename], result['detections'])
                    result.update(annotated_image=path, annotation_padding_top=padding)
                records.append(dict(file=filename, round=round_index + 1, **result))
        timings = sorted(row['latency_ms'] for row in records)
        first = [row for row in records if row['round'] == 1]
        scores = [box['confidence'] for row in first for box in row['detections']]
        summary[size] = dict(
            settings=asdict(settings),
            device=detector.device, cpu_fallback=detector.fallback_reason,
            mean_ms=statistics.mean(timings), median_ms=statistics.median(timings),
            p95_ms=timings[max(0, int(len(timings) * .95 + .999999) - 1)],
            smoke_proposal_images=sum(bool(row['detections']) for row in first),
            smoke_boxes=len(scores), mean_box_confidence=statistics.mean(scores) if scores else None,
            precision=None, recall=None, f1=None, false_positives=None, false_negatives=None,
        )
        save_json(output / f'predictions_{size}.json', records)
        print(f'{size}: {summary[size]}', flush=True)
        # O'lchamlar bir-birining model xotirasini saqlab qolmasin.
        del detector
    save_json(output / 'benchmark.json', dict(
        model_sha256=MODEL_SHA256, settings=asdict(DetectionSettings()),
        image_count=len(files), rounds=rounds, warmup_per_size=3, summary=summary,
        ground_truth_confirmed=False, threshold_selection='pending', tiling='disabled pending labeled quality evidence',
        timing='Synchronized predict: preprocessing, model, NMS; excludes decoding, rendering, queue wait and TCP. Model sizes run sequentially; not a capacity benchmark.',
    ))
    lines = ['# Model C TCP integration benchmark', '',
             'Accuracy optimization is pending confirmed human labels. Default remains baseline 640/conf=0.20/IoU=0.45.',
             '960 and 1280 are candidates, not proven improvements. No threshold grid or tiled inference was selected without labels.', '',
             f'{len(files)} identical unlabeled images; {rounds} measured rounds and 3 warmups per size. FP32, square letterbox, smoke class only.', '',
             '| Size | Device | Smoke proposal images | Smoke boxes | Mean ms | Median ms | p95 ms |',
             '|---|---|---:|---:|---:|---:|---:|']
    for size, result in summary.items():
        lines.append(f'| {size} | {result["device"]} | {result["smoke_proposal_images"]}/{len(files)} | {result["smoke_boxes"]} | {result["mean_ms"]:.2f} | {result["median_ms"]:.2f} | {result["p95_ms"]:.2f} |')
    lines += ['', 'Confidence and proposal-count changes do not establish fewer false negatives or fewer false positives.',
              'Precision, recall, F1, FP and FN: not measured; no confirmed ground truth or independent final test set exists.',
              'Latency includes preprocessing/model/NMS and device synchronization, not disk decoding, annotation, queue wait or TCP.',
              'Related factory frames are not independent test scenes. Human reviewers must assign scene/camera/time groups before calibration/test separation.',
              'Annotators should use clean images and contact sheets under output/model_comparison, not prediction overlays.',
              'ground_truth_pending.json contains no assigned labels. Mark positives/negatives, all smoke boxes, faint/distant/small tags, reviewer, group and split.',
              'After confirmation: tune imgsz/confidence/IoU on calibration groups only; compare baseline versus frozen candidate once on separate final groups.',
              'Use one-to-one box matching at IoU >=0.50 for TP/FP/FN. Report faint/distant/small subsets and negatives separately; evaluate tiling only on calibration data.',
              'Annotations use #00BFFF with SMOKE and confidence percentage, and no fire boxes. PNGs use unique filenames and never overwrite source images.',
              'A 32-pixel top margin is added only when needed to keep the label above a top-edge box; response boxes remain in original-image coordinates.', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Offline Model C inference-size benchmark; no accuracy claims')
    parser.add_argument('--images', type=Path, default=ROOT / 'output/model_comparison/images')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/model_c_integration')
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    benchmark(args.images.resolve(), args.output.resolve(), args.rounds)


if __name__ == '__main__':
    main()
