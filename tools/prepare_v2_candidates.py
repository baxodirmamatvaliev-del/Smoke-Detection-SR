# Tasdiqlangan eski kadrlarni chetlab, V2 uchun faqat vaqtinchalik tutun takliflarini tayyorlaydi.
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

from servers.smoke_detector import DetectionSettings, ROOT, SmokeDetector
from tools.prepare_company_dataset import DEFAULT_DATASET, write_json

DEST = ROOT / 'dataset/company_smoke_v2_candidates'
BEST = ROOT / 'output/model_c_finetune/full/weights/best.pt'
BEST_HASH = '53c3b96cb08f6bedd097c0ac7536cbf9cf0b42571e60a6e1d9ae126cf7a0995c'


def candidates():
    inventory = json.loads((DEFAULT_DATASET / 'inventory.json').read_text())
    reviewed = {row['sha256'] for row in json.loads((DEFAULT_DATASET / 'manifest.json').read_text())}
    validation = {row['leakage_group'] for row in inventory if row['sha256'] in reviewed and row['event_hint'] == '2026-11-20'}
    rows = [row for row in inventory if row['sha256'] not in reviewed and row['leakage_group'] not in validation]
    # Bitta yaqin kadr guruhidan bir nechta mazmunan farqli rasm ko'rishga ruxsat beriladi.
    return rows, reviewed, validation


def rank(rows):
    screening = json.loads((DEFAULT_DATASET / 'screening.json').read_text())['predictions']
    buckets = defaultdict(list)
    for row in rows:
        boxes = screening[row['sha256']]['detections']
        scores = [box['confidence'] for box in boxes]
        small = any((b['xyxy'][2] - b['xyxy'][0]) * (b['xyxy'][3] - b['xyxy'][1]) < row['width'] * row['height'] * .02 for b in boxes)
        confidence = max(scores, default=0)
        category = 'small' if small else 'faint' if 0 < confidence < .30 else 'clear' if confidence >= .50 else 'missed_candidate'
        bucket = (category, row['event_hint'], row['camera_hint'], int(row['brightness'] // 30))
        buckets[bucket].append(row)
    for bucket in buckets.values():
        bucket.sort(key=lambda row: hashlib.sha256(('v2' + row['sha256']).encode()).hexdigest())
    selected, used = [], set()
    while any(buckets.values()) and len(selected) < 500:
        for bucket in buckets.values():
            if not bucket:
                continue
            row = bucket.pop()
            # Bitlar bo'yicha o'xshashlikni yumshatamiz; aniq piksel takrorlari inventoryda allaqachon olingan.
            key = (row['event_hint'], row['dhash'], row['captured_at_hint'][:16] if row['captured_at_hint'] else '')
            if key in used:
                continue
            used.add(key)
            selected.append(row)
            if len(selected) == 500:
                break
    return selected


def prepare():
    rows, reviewed, validation = candidates()
    selected = rank(rows)
    print(f'Unused {len(rows)}, selected {len(selected)}, excluded validation groups {sorted(validation)}', flush=True)
    if DEST.exists():
        raise ValueError(f'Destination already exists: {DEST}')
    with BEST.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != BEST_HASH:
            raise ValueError('Fine-tuned checkpoint hash differs')
    DEST.mkdir(parents=True)
    (DEST / 'images').mkdir()
    write_json(DEST / 'selection.json', dict(unused=len(rows), selected=len(selected), validation_groups=sorted(validation),
        provisional=True, note='Candidate categories are model hypotheses, never human labels.'))
    original = SmokeDetector(DetectionSettings(confidence=.10, imgsz=960, save_annotations=False))
    # V2 model uchun mavjud ishonchli server yuklash va SHA-256 tekshiruvi ishlatiladi.
    tuned = SmokeDetector(DetectionSettings(weights=str(BEST.relative_to(ROOT)), confidence=.10, imgsz=960, save_annotations=False))
    manifest = []
    source_counts = defaultdict(int)
    with zipfile.ZipFile(ROOT / 'dataset/C.zip') as c, zipfile.ZipFile(ROOT / 'dataset/C1.zip') as c1:
        archives = {'C.zip': c, 'C1.zip': c1}
        for index, row in enumerate(selected):
            source = row['sources'][0]
            source_counts[source['archive']] += 1
            data = archives[source['archive']].read(source['member'])
            if hashlib.sha256(data).hexdigest() != row['sha256'] or row['sha256'] in reviewed:
                raise ValueError('Source hash mismatch')
            image = original.cv2.imdecode(original.np.frombuffer(data, dtype='uint8'), original.cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Could not decode candidate')
            first = original.predict(image)['detections']
            second = tuned.predict(image)['detections']
            boxes = sorted(first + second, key=lambda box: -box['confidence'])
            score = max((box['confidence'] for box in boxes), default=0)
            small = any((box['xyxy'][2] - box['xyxy'][0]) * (box['xyxy'][3] - box['xyxy'][1])
                        < row['width'] * row['height'] * .02 for box in boxes)
            tags = (['potential_small_or_distant'] if small else [])
            tags += ['potential_clear' if score >= .50 else
                     'potential_faint' if score else 'possible_missed_smoke']
            proposals = []
            for box in boxes:
                a = box['xyxy']
                if any(sum(max(0, min(a[i+2], b[i+2])-max(a[i], b[i])) for i in range(2)) > 0 and
                       all(abs(a[i]-b[i]) < 20 for i in range(4)) for b in proposals):
                    continue
                proposals.append(a)
            name = f'v2_{index+1:04d}_{row["sha256"][:12]}.jpg'
            (DEST / 'images' / name).write_bytes(data)
            manifest.append(dict(file=name, sha256=row['sha256'], width=row['width'], height=row['height'],
                leakage_group=row['leakage_group'], near_duplicate_group=row['near_duplicate_group'],
                event_hint=row['event_hint'], camera_hint=row['camera_hint'],
                candidate_tags=tags, human_status='unreviewed', split=None,
                provisional_boxes=[dict(xyxy=box, approved=False) for box in proposals],
                model_votes=dict(original=len(first), finetuned=len(second))))
            if (index+1) % 50 == 0:
                write_json(DEST / 'manifest.json', manifest)
                print(f'Prepared {index+1}/{len(selected)}', flush=True)
    write_json(DEST / 'manifest.json', manifest)
    write_json(DEST / 'groups.json', {row['leakage_group']: None for row in manifest})
    write_json(DEST / 'report.json', dict(unused=len(rows), candidates=len(manifest),
        archives=dict(source_counts),
        original_proposals=sum(row['model_votes']['original'] for row in manifest),
        finetuned_proposals=sum(row['model_votes']['finetuned'] for row in manifest),
        human_confirmed=0, validation_groups_excluded=sorted(validation)))


if __name__ == '__main__':
    prepare()
