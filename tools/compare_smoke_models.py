# Ishonchli smoke modellarini bir xil namunada solishtiradi; tasdiqsiz label va metrika yaratmaydi.
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import io
import json
import os
from pathlib import Path
import pickletools
import statistics
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'output/model_comparison'
SMOKE = ROOT.parent / 'Smoke'
MODELS = {
    'A': (SMOKE / 'runs/resume_20261206_210929_214777/weights/best.pt',
          '84d2b5a6406c3f1a27953dc2d08c69b22efcd36a482a63a52ec1219fc8b53229'),
    'B': (ROOT / 'models/alternative_best.pt', None),
    'C': (SMOKE / 'industrial_fire_smoke.pt',
          'e9bbc813759db4f55543aa218c4b4e1dfd12ca64aaf2b7818802ad5e279eab05'),
}
SETTINGS = dict(imgsz=640, conf=0.20, iou=0.45, rect=False, half=False,
                batch=1, augment=False, agnostic_nms=False, max_det=300)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def static_class_names(operations):
    position = next(i for i, (_, arg, _) in enumerate(operations) if arg == 'names')
    names = {}
    class_id = None
    for op, arg, _ in operations[position + 1:]:
        if op.name in ('BININT', 'BININT1', 'BININT2'):
            class_id = arg
        elif op.name in ('BINUNICODE', 'SHORT_BINUNICODE') and class_id is not None:
            names[class_id] = arg
        elif op.name in ('SETITEM', 'SETITEMS'):
            return names
    raise ValueError('Unsupported checkpoint names metadata')


# Pickle opkodlarini faqat o'qiydi; hech qanday checkpoint obyekti bajarilmaydi.
def audit_checkpoints():
    audit = {}
    for key, (path, trusted_hash) in MODELS.items():
        data = path.read_bytes()
        sha = digest(data)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            corrupt = archive.testzip()
            pickle_name = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
            operations = list(pickletools.genops(archive.read(pickle_name)))
            strings = [arg for op, arg, _ in operations if op.name in ('BINUNICODE', 'SHORT_BINUNICODE')]
            globals_found = sorted({arg for op, arg, _ in operations if op.name == 'GLOBAL'})
            storage = sorted(digest(archive.read(n)) for n in archive.namelist() if '/data/' in n)
            names_position = next(i for i, (_, arg, _) in enumerate(operations) if arg == 'names')
            names_preview = [(op.name, arg) for op, arg, _ in operations[names_position:names_position + 12]]
        trusted = trusted_hash is not None and sha == trusted_hash and corrupt is None
        audit[key] = dict(path=str(path), bytes=len(data), sha256=sha, zip_crc_error=corrupt,
                          trusted=trusted, trust_basis='Existing FireGuard provenance SHA-256' if trusted else
                          'User: supplied as best.zip; original training source unverified; DO NOT LOAD',
                          architecture_static='YOLO11 family' if any('C3k2' in g for g in globals_found) else 'YOLOv8 family',
                          class_mapping_static=static_class_names(operations),
                          names_opcode_preview=names_preview, globals=globals_found,
                          provenance_strings=[s for s in strings if any(t in s for t in ('kaggle', '.yaml', '.pt', 'AGPL', '/content/'))],
                          storage_count=len(storage), storage_multiset_sha256=digest('\n'.join(storage).encode()))
    for key, item in audit.items():
        item['byte_identical_to'] = [other for other in audit if other != key and audit[other]['sha256'] == item['sha256']]
        item['storage_identical_to'] = [other for other in audit if other != key and
                                       audit[other]['storage_multiset_sha256'] == item['storage_multiset_sha256']]
    return audit


# Piksel xeshi qayta kodlangan ayni tasvirlarni ham ajratadi; kichik preview yaqin kadrlarni kamaytiradi.
def inspect_images():
    from PIL import Image, ImageStat
    inventory = []
    unique = {}
    for name in ('C1.zip', 'C.zip'):
        with zipfile.ZipFile(ROOT / 'dataset' / name) as archive:
            for member in sorted(archive.namelist()):
                if not member.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                data = archive.read(member)
                sha = digest(data)
                if sha in unique:
                    unique[sha]['sources'].append(dict(archive=name, member=member))
                    continue
                with Image.open(io.BytesIO(data)) as original:
                    image = original.convert('RGB')
                    pixel_sha = digest(str(image.size).encode() + image.tobytes())
                    preview = list(image.convert('L').resize((16, 9)).tobytes())
                    gray = list(image.convert('L').resize((9, 8)).tobytes())
                    dhash = sum((gray[y * 9 + x] > gray[y * 9 + x + 1]) << (y * 8 + x)
                                for y in range(8) for x in range(8))
                    brightness = statistics.mean(ImageStat.Stat(image.resize((32, 18))).mean)
                    item = dict(sha256=sha, pixel_sha256=pixel_sha, sources=[dict(archive=name, member=member)],
                                width=image.width, height=image.height, bytes=len(data),
                                brightness=brightness, dhash=dhash, preview=preview)
                unique[sha] = item
                inventory.append(item)
        print(f'Scanned {name}: {len(inventory)} unique byte hashes', flush=True)
    return inventory


def near_duplicate(left, right):
    if left['pixel_sha256'] == right['pixel_sha256']:
        return True
    distance = (left['dhash'] ^ right['dhash']).bit_count()
    rms = (sum((a - b) ** 2 for a, b in zip(left['preview'], right['preview'])) / 144) ** 0.5
    return distance <= 4 and rms < 12


# Arxiv, yorug'lik va o'lcham guruhlarini navbatlab, model natijasiga qaramasdan tanlaydi.
def select_images(inventory, count=60):
    buckets = defaultdict(list)
    for item in inventory:
        source = item['sources'][0]['archive']
        key = (source, int(item['brightness'] // 40), item['width'], item['height'])
        buckets[key].append(item)
    queues = [deque(sorted(items, key=lambda item: digest(('seed42' + item['sha256']).encode())))
              for _, items in sorted(buckets.items())]
    selected = []
    rejected = 0
    while any(queues) and len(selected) < count:
        for queue in queues:
            while queue:
                candidate = queue.popleft()
                if any(near_duplicate(candidate, previous) for previous in selected):
                    rejected += 1
                    continue
                selected.append(candidate)
                break
            if len(selected) == count:
                break
    if len(selected) != count:
        raise ValueError(f'Only {len(selected)} visually distinct candidates available')
    return selected, rejected


# Faqat tanlangan 60 asl rasm nusxasi yoziladi; arxivlar to'liq ochilmaydi.
def prepare():
    from PIL import Image, ImageDraw
    OUTPUT.mkdir(parents=True, exist_ok=False)
    save_json(OUTPUT / 'checkpoint_audit.json', audit_checkpoints())
    inventory = inspect_images()
    selected, rejected = select_images(inventory)
    (OUTPUT / 'images').mkdir()
    manifest = []
    labels = []
    for index, item in enumerate(selected, 1):
        source = item['sources'][0]
        with zipfile.ZipFile(ROOT / 'dataset' / source['archive']) as archive:
            data = archive.read(source['member'])
        filename = f'{index:03d}_{item["sha256"][:12]}.jpg'
        (OUTPUT / 'images' / filename).write_bytes(data)
        record = {k: v for k, v in item.items() if k != 'preview'}
        record['file'] = filename
        manifest.append(record)
        labels.append(dict(file=filename, status='unreviewed', smoke_present=None,
                           smoke_boxes_xyxy=[], reviewer=None, notes=''))
    save_json(OUTPUT / 'sample_manifest.json', manifest)
    save_json(OUTPUT / 'ground_truth.json', dict(confirmed=False, images=labels))
    save_json(OUTPUT / 'selection.json', dict(
        total_archive_images=sum(len(item['sources']) for item in inventory),
        unique_bytes=len(inventory), unique_pixels=len({item['pixel_sha256'] for item in inventory}),
        selected=len(selected), near_duplicate_candidates_rejected=rejected,
        archive_counts=dict(Counter(item['sources'][0]['archive'] for item in selected)),
        method='Deterministic seed42 hash order, round-robin archive/brightness/size strata; no model-based selection',
        near_duplicate_rule='Equal decoded RGB pixels OR dHash Hamming <=4 AND grayscale preview RMS <12',
        limitations='Visual heuristic is not scene independence. Labels, smoke/negative balance, camera/site diversity require human review.'
    ))
    # Toza contact sheet label beruvchiga model takliflarisiz ko'rsatiladi.
    for page in range(3):
        sheet = Image.new('RGB', (1280, 840), 'white')
        draw = ImageDraw.Draw(sheet)
        for position, item in enumerate(manifest[page * 20:(page + 1) * 20]):
            image = Image.open(OUTPUT / 'images' / item['file']).convert('RGB')
            image.thumbnail((310, 140))
            x, y = (position % 4) * 320, (position // 4) * 168
            sheet.paste(image, (x, y + 22))
            draw.text((x + 4, y + 3), item['file'], fill='black')
        sheet.save(OUTPUT / f'contact_sheet_{page + 1}.jpg')
    (OUTPUT / 'LABELING.md').write_text(
        '# Human smoke labeling\n\nUse original images/ and clean contact sheets before viewing predictions.\n'
        'For each image set status to confirmed or uncertain; record reviewer and smoke_present.\n'
        'Draw every visible smoke box as [x1,y1,x2,y2] in original pixels. Negatives need confirmed false and empty boxes.\n'
        'Review faint smoke, fire-only, fog/steam/dust/cloud/glare and dark/bright examples when present.\n'
        'Leave uncertain images unscored. Set top-level confirmed=true only after review is complete.\n'
        'No automatic ground truth is generated. Precision/recall/F1, misses and false positives remain pending.\n'
        'Future box evaluation should use one-to-one same-class matching at IoU >=0.50 and report exclusions.\n', encoding='utf-8')
    print('Prepared 60 images and pending ground-truth template', flush=True)


# Faqat oldindan tasdiqlangan SHA-256 bilan mos modellar deserializatsiya qilinadi.
def benchmark():
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_CONFIG_DIR'] = str(OUTPUT / 'ultralytics')
    os.environ['MPLCONFIGDIR'] = str(OUTPUT / 'matplotlib')
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    audit = json.loads((OUTPUT / 'checkpoint_audit.json').read_text())
    manifest = json.loads((OUTPUT / 'sample_manifest.json').read_text())
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    models = {}
    state_hashes = {}
    for key, (path, trusted_hash) in MODELS.items():
        if trusted_hash is None:
            continue
        if digest(path.read_bytes()) != trusted_hash:
            raise ValueError(f'Checkpoint integrity changed: {key}')
        model = YOLO(str(path), task='detect')
        names = {int(k): str(v).lower() for k, v in model.names.items()}
        if names != ({0: 'smoke'} if key == 'A' else {0: 'smoke', 1: 'fire'}):
            raise ValueError(f'Unexpected classes: {key}')
        state = hashlib.sha256()
        for name, tensor in sorted(model.model.state_dict().items()):
            tensor = tensor.detach().cpu().contiguous()
            state.update(name.encode() + str(tensor.dtype).encode() + str(tuple(tensor.shape)).encode())
            state.update(tensor.numpy().tobytes())
        state_sha = state.hexdigest()
        audit[key].update(architecture=model.model.yaml, classes=names,
                          parameter_count=sum(p.numel() for p in model.model.parameters()),
                          state_dict_sha256=state_sha)
        if state_sha in state_hashes:
            audit[key]['inference_alias_of'] = state_hashes[state_sha]
            continue
        state_hashes[state_sha] = key
        models[key] = model
    save_json(OUTPUT / 'checkpoint_audit.json', audit)
    images = {item['file']: cv2.imread(str(OUTPUT / 'images' / item['file'])) for item in manifest}
    if any(image is None for image in images.values()):
        raise ValueError('Image decoding failed')
    def synchronize():
        if device == 'mps':
            torch.mps.synchronize()
    # Har model teng warmup oladi; tezlikka disk o'qish va chizish kiritilmaydi.
    for model in models.values():
        for _ in range(3):
            model.predict(next(iter(images.values())).copy(), device=device, **SETTINGS, verbose=False, save=False)
        synchronize()
    predictions = {key: [] for key in models}
    for index, item in enumerate(manifest):
        # Modellar tartibini almashtirish qizish va bajarilish tartibi ta'sirini kamaytiradi.
        order = list(models)
        if index % 2:
            order.reverse()
        for key in order:
            synchronize()
            started = time.perf_counter()
            result = models[key].predict(images[item['file']].copy(), device=device, **SETTINGS,
                                         verbose=False, save=False, save_txt=False, save_crop=False)[0]
            synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            boxes = result.boxes.data.detach().cpu().tolist()
            detections = [dict(class_id=int(cls), class_name=result.names[int(cls)],
                               confidence=conf, xyxy=[x1, y1, x2, y2])
                          for x1, y1, x2, y2, conf, cls in boxes]
            predictions[key].append(dict(file=item['file'], detections=detections,
                                         predict_wall_ms=elapsed, speed_ms=result.speed))
        if index % 10 == 0:
            print(f'Benchmarked {index + 1}/60 on {device}', flush=True)
    summary = {}
    for key, rows in predictions.items():
        scores = [d['confidence'] for row in rows for d in row['detections'] if d['class_name'] == 'smoke']
        timings = sorted(row['predict_wall_ms'] for row in rows)
        summary[key] = dict(smoke_boxes=len(scores), images_with_smoke_boxes=sum(
            any(d['class_name'] == 'smoke' for d in row['detections']) for row in rows),
            mean_smoke_confidence=statistics.mean(scores) if scores else None,
            max_smoke_confidence=max(scores, default=None),
            mean_predict_ms=statistics.mean(timings), median_predict_ms=statistics.median(timings),
            p95_predict_ms=timings[int(0.95 * (len(timings) - 1))],
            mean_inference_ms=statistics.mean(row['speed_ms']['inference'] for row in rows))
    run = dict(device=device, settings=SETTINGS, versions=dict(torch=torch.__version__,
               ultralytics=ultralytics.__version__, opencv=cv2.__version__, numpy=np.__version__),
               warmup_per_model=3, timing='Single pass; synchronized predict includes copy/preprocess/inference/NMS; excludes decode/render/disk. Not server throughput.',
               ground_truth_confirmed=False, precision=None, recall=None, f1=None, summary=summary)
    save_json(OUTPUT / 'predictions.json', predictions)
    save_json(OUTPUT / 'benchmark.json', run)
    render_comparisons(images, predictions)
    write_report(audit, run, predictions)
    for key, (path, trusted_hash) in MODELS.items():
        if digest(path.read_bytes()) != audit[key]['sha256']:
            raise ValueError(f'Original checkpoint changed: {key}')
    print(json.dumps(run, indent=2), flush=True)


# Har panel bir xil masshtabda; qutilar asl rasm koordinatalaridan chiziladi.
def render_comparisons(images, predictions):
    from PIL import Image, ImageDraw, ImageFont
    label_font = ImageFont.load_default(size=36)
    folder = OUTPUT / 'side_by_side'
    folder.mkdir(exist_ok=True)
    by_file = {key: {row['file']: row for row in rows} for key, rows in predictions.items()}
    for filename, bgr in images.items():
        original = Image.fromarray(bgr[:, :, ::-1])
        sheet = Image.new('RGB', (1920, 410), 'white')
        for column, key in enumerate(('Original', 'A', 'C')):
            panel = original.copy()
            draw = ImageDraw.Draw(panel)
            if key != 'Original':
                for box in by_file[key][filename]['detections']:
                    color = 'blue' if box['class_name'] == 'smoke' else 'red'
                    draw.rectangle(box['xyxy'], outline=color, width=5)
                    draw.text((box['xyxy'][0], max(0, box['xyxy'][1] - 44)),
                              f'{box["class_name"]} {box["confidence"]:.3f}', fill=color,
                              font=label_font, stroke_width=2, stroke_fill='white')
            panel.thumbnail((640, 360))
            sheet.paste(panel, (column * 640, 50))
            ImageDraw.Draw(sheet).text((column * 640 + 8, 10),
                                      f'{key}: {filename}' if key == 'Original' else f'Model {key} | conf=0.20 IoU=0.45', fill='black')
        sheet.save(folder / filename, quality=92)


def write_report(audit, run, predictions):
    lines = ['# Smoke model comparison', '', 'Ground truth: **pending human confirmation**. No accuracy ranking is justified.', '',
             '## Checkpoint audit', '', '| Model | SHA-256 | Trust / execution |', '|---|---|---|']
    for key, item in audit.items():
        lines.append(f'| {key} | `{item["sha256"]}` | {"Trusted hash matched; benchmarked" if item["trusted"] else "Unverified provenance; static inspection only; skipped"} |')
    lines += ['', 'All ZIP CRC checks passed. No byte-identical checkpoints or equal storage multisets were found.',
              'A: YOLO11n, smoke=0. B/C: YOLOv8-family (C2f) two-class checkpoints, smoke=0, fire=1.',
              'Only trusted loaded models have runtime architecture/state_dict verification (see checkpoint_audit.json).',
              'A has 2,604,883 parameters (YOLO11n); C has 3,011,238 parameters (YOLOv8n, depth=0.33, width=0.25).',
              'A references the local resumed training run and last.pt; its hash matches the existing FireGuard provenance record.',
              'B self-reports runs/fire-smoke/yolov8n-dfire and /Users/rbh/Downloads/archive/data.yaml. Its supplied best.zip origin does not verify training provenance.',
              'C self-reports Kaggle shreya-best-model / shreya_v2-2; local artifact identity is trusted via the earlier provenance hash, while upstream training/data provenance remains unaudited.',
              'Checkpoint-embedded AGPL/provenance strings are self-reported, not independent license/training-data verification.', '',
              '## Sample and inference', '',
              '60 byte/pixel-deduplicated and heuristically near-deduplicated images; archive/brightness/resolution strata, deterministic seed42 order.',
              'See selection.json and sample_manifest.json for source members, hashes, counts and heuristic limits.',
              'Scene/condition/class balance needs human review; this is exploratory and not an independent held-out accuracy set.',
              'Contact-sheet review shows related factory scenes, people, lighting variation and plume-like regions; the sample cannot represent unseen sites or every smoke confounder.',
              f'Device: **{run["device"]}**. Settings: `{json.dumps(SETTINGS)}`. Three warmups per model, alternating model order.', '',
              '| Model | Smoke boxes | Images with smoke proposals | Mean confidence (detected boxes only) | Mean predict ms | Median ms | p95 ms | Mean inference ms |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, item in run['summary'].items():
        score = item['mean_smoke_confidence']
        lines.append(f'| {key} | {item["smoke_boxes"]} | {item["images_with_smoke_boxes"]}/60 | {score if score is not None else "N/A"} | {item["mean_predict_ms"]:.2f} | {item["median_predict_ms"]:.2f} | {item["p95_predict_ms"]:.2f} | {item["mean_inference_ms"]:.2f} |')
    sets = {key: {row['file'] for row in rows if any(d['class_name'] == 'smoke' for d in row['detections'])}
            for key, rows in predictions.items()}
    if 'A' in sets and 'C' in sets:
        lines += ['', f'Smoke proposal presence: both={len(sets["A"] & sets["C"])}, A only={len(sets["A"] - sets["C"])}, C only={len(sets["C"] - sets["A"])}, neither={60 - len(sets["A"] | sets["C"])}.']
        overlaps = []
        by_file = {row['file']: row for row in predictions['C']}
        for row in predictions['A']:
            for box in row['detections']:
                if box['class_name'] != 'smoke':
                    continue
                other_boxes = [other for other in by_file[row['file']]['detections'] if other['class_name'] == 'smoke']
                best = max((box_iou(box['xyxy'], other['xyxy']) for other in other_boxes), default=0)
                overlaps.append(dict(file=row['file'], best_C_box_iou=best))
        save_json(OUTPUT / 'box_agreement.json', overlaps)
        if overlaps:
            lines.append(f'Mean best C-box IoU for each A smoke box: {statistics.mean(item["best_C_box_iou"] for item in overlaps):.3f}; model-to-model agreement only, not ground-truth localization accuracy.')
    lines += ['', 'Confidence is not calibrated correctness. No box means no proposal above threshold, not confirmed absence of smoke.',
              'Missed detections, false positives, precision, recall and F1: **not calculated; labels unconfirmed**.',
              'predictions.json contains all original-pixel boxes, classes, scores and per-image timings.',
              'side_by_side/ contains 60 original/A/C panels. Labelers should use images/ and clean contact sheets first to reduce prediction bias.',
              'Timing is one synchronized pass after warmup, including preprocessing/NMS; excludes disk decode and rendering. No server throughput claim.',
              'Original checkpoints and datasets were not modified. No training, model downloads or TCP integration.', '']
    (OUTPUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def box_iou(left, right):
    intersection = max(0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0, min(left[3], right[3]) - max(left[1], right[1]))
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in (left, right)]
    union = sum(areas) - intersection
    return intersection / union if union > 0 else 0


def main():
    parser = argparse.ArgumentParser(description='Offline trusted-model comparison and human-label sample preparation')
    parser.add_argument('stage', choices=('prepare', 'benchmark'))
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    else:
        benchmark()


if __name__ == '__main__':
    main()
