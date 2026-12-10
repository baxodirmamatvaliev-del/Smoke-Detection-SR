# Kompaniya arxivlaridan takrorsiz namuna va faqat vaqtinchalik model qutilarini tayyorlaydi.
import argparse
from collections import Counter, defaultdict, deque
from dataclasses import replace
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import re
import zipfile

from servers.smoke_detector import DetectionSettings, MODEL_SHA256, ROOT, SmokeDetector
from tools.compare_smoke_models import inspect_images, near_duplicate

DEFAULT_DATASET = ROOT / 'dataset/company_smoke_v1'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# Kamera va vaqt nomdan faqat taxmin qilinadi; bu ma'lumot inson tasdig'i o'rnini bosmaydi.
def capture_hints(member):
    name = Path(member).name
    camera = re.search(r'camera-(\d+)', name) or re.search(r'^_(\d+)_', name)
    date = re.match(r'(20\d{6})_(\d{6})_', name)
    epoch = re.match(r'^_\d+_(\d{13})', name)
    if date:
        captured = datetime.strptime(''.join(date.groups()), '%Y%m%d%H%M%S').replace(tzinfo=timezone(timedelta(hours=9)))
    elif epoch:
        captured = datetime.fromtimestamp(int(epoch[1]) / 1000, timezone(timedelta(hours=9)))
    else:
        captured = None
    return dict(camera_hint=camera[1] if camera else 'unknown',
                captured_at_hint=captured.isoformat() if captured else None,
                event_hint=captured.date().isoformat() if captured else 'unknown_capture')


def frames_are_near(left, right):
    if left['pixel_sha256'] == right['pixel_sha256']:
        return True
    return (left['dhash'] ^ right['dhash']).bit_count() <= 4 and near_duplicate(left, right)


# Yaqin kadrlar va bir kunlik capture hodisalari bitta konservativ leakage guruhiga birlashtiriladi.
def group_frames(inventory):
    parent = list(range(len(inventory)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    def merge(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)
    near_pairs = []
    for left, item in enumerate(inventory):
        for right in range(left):
            if frames_are_near(item, inventory[right]):
                merge(left, right)
                near_pairs.append((right, left))
    near_roots = [find(i) for i in range(len(inventory))]
    for index, item in enumerate(inventory):
        item['near_duplicate_group'] = f'near_{near_roots[index]:04d}'
        item.update(capture_hints(item['sources'][0]['member']))
    events = {}
    for index, item in enumerate(inventory):
        event = item['event_hint']
        if event in events:
            merge(index, events[event])
        else:
            events[event] = index
    for index, item in enumerate(inventory):
        item['leakage_group'] = f'capture_{find(index):04d}'
    return near_pairs


def inventory_stage(destination):
    destination.mkdir(parents=True, exist_ok=False)
    archives = {name: dict(bytes=(ROOT / 'dataset' / name).stat().st_size,
                           sha256=file_hash(ROOT / 'dataset' / name)) for name in ('C.zip', 'C1.zip')}
    inventory = inspect_images()
    # Bayt va qayta kodlangan bir xil piksel nusxalari yangi datasetdan chiqariladi.
    pixels = {}
    for item in inventory:
        if item['pixel_sha256'] in pixels:
            pixels[item['pixel_sha256']]['sources'].extend(item['sources'])
        else:
            pixels[item['pixel_sha256']] = item
    inventory = list(pixels.values())
    pairs = group_frames(inventory)
    write_json(destination / 'inventory.json', inventory)
    write_json(destination / 'near_duplicate_pairs.json', [
        [inventory[left]['sha256'], inventory[right]['sha256']] for left, right in pairs])
    write_json(destination / 'provenance.json', dict(archives=archives, model_sha256=MODEL_SHA256,
        total_images=sum(len(item['sources']) for item in inventory), unique_images=len(inventory),
        exact_duplicates_removed=sum(len(item['sources']) - 1 for item in inventory),
        near_duplicate_pairs=len(pairs), near_duplicate_groups=len({item['near_duplicate_group'] for item in inventory}),
        leakage_groups=len({item['leakage_group'] for item in inventory}),
        grouping='Connected near-duplicate frames merged across archives, then capture-day event hints merged across cameras; unknown dates grouped conservatively. Not verified camera/event identities.',
        near_duplicate_rule='Equal pixels OR 64-bit dHash distance <=4 AND grayscale preview RMS <12'))
    print('Inventory and conservative groups saved', flush=True)


# Barcha noyob kadrlar ko'riladi; hech bir avtomatik quti tasdiqlangan label sifatida yozilmaydi.
def screen_stage(destination):
    import cv2
    import numpy as np
    inventory = json.loads((destination / 'inventory.json').read_text())
    path = destination / 'screening.json'
    if path.exists():
        raise ValueError('Screening already exists; preserve it or use a new dataset directory')
    settings = replace(DetectionSettings(), imgsz=960, confidence=.10, save_annotations=False)
    detector = SmokeDetector(settings)
    results = {}
    with zipfile.ZipFile(ROOT / 'dataset/C.zip') as c, zipfile.ZipFile(ROOT / 'dataset/C1.zip') as c1:
        archives = {'C.zip': c, 'C1.zip': c1}
        for index, item in enumerate(inventory):
            source = item['sources'][0]
            data = archives[source['archive']].read(source['member'])
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Image decode failed: {source["member"]}')
            result = detector.predict(image)
            results[item['sha256']] = result
            if (index + 1) % 100 == 0:
                print(f'Provisional screening {index + 1}/{len(inventory)} on {detector.device}', flush=True)
    write_json(path, dict(confirmed=False, model_sha256=MODEL_SHA256, imgsz=960, confidence=.10,
                         iou=.45, device=detector.device, predictions=results))


# Smoke taxminlari bilan birga model o'tkazib yuborishi mumkin bo'lgan negativ nomzodlar ham tanlanadi.
def candidate_tags(item, boxes):
    area = item['width'] * item['height']
    score = max((box['confidence'] for box in boxes), default=0)
    tags = []
    if score >= .50:
        tags.append('potential_clear_smoke')
    if 0 < score < .30:
        tags.append('potential_faint_smoke')
    if any((box['xyxy'][2] - box['xyxy'][0]) * (box['xyxy'][3] - box['xyxy'][1]) / area < .02 for box in boxes):
        tags.append('potential_small_or_distant_smoke')
    if not boxes or any((box['xyxy'][2] - box['xyxy'][0]) * (box['xyxy'][3] - box['xyxy'][1]) / area > .25 for box in boxes):
        tags.append('potential_hard_negative')
    return tags or ['ambiguous_smoke_candidate']


def select_sample(inventory, predictions, count):
    buckets = defaultdict(list)
    for item in inventory:
        tags = candidate_tags(item, predictions[item['sha256']]['detections'])
        item['candidate_tags'] = tags
        primary = 'potential_small_or_distant_smoke' if 'potential_small_or_distant_smoke' in tags else tags[0]
        minute = (item['captured_at_hint'] or 'unknown')[:16]
        key = (primary, item['event_hint'], minute, item['camera_hint'], int(item['brightness'] // 40), item['width'])
        buckets[key].append(item)
    queues = [deque(sorted(rows, key=lambda row: (-row.get('quality_score', 0), hashlib.sha256(('company1000' + row['sha256']).encode()).hexdigest())))
              for _, rows in sorted(buckets.items())]
    selected, leftovers, used_groups = [], [], set()
    while any(queues):
        for queue in queues:
            if not queue:
                continue
            item = queue.popleft()
            if item['near_duplicate_group'] in used_groups:
                leftovers.append(item)
            else:
                selected.append(item)
                used_groups.add(item['near_duplicate_group'])
    # Zanjir orqali birlashgan komponent ichidan ham bevosita farqli kadrlar avval olinadi.
    selected = selected[:count]
    deferred = []
    for item in leftovers:
        if len(selected) == count:
            break
        if any(frames_are_near(item, previous) for previous in selected):
            deferred.append(item)
        else:
            selected.append(item)
    # Kerakli noyob rasmlar soni uchun o'xshash kadrlar yashirilmaydi va bir leakage guruhida qoladi.
    selected = (selected + deferred)[:count]
    if len(selected) != count:
        raise ValueError('Not enough unique images')
    return selected


def select_stage(destination, count):
    inventory = json.loads((destination / 'inventory.json').read_text())
    quality_path = destination / 'quality.json'
    quality = json.loads(quality_path.read_text())
    for item in inventory:
        item.update(quality[item['sha256']])
    screening = json.loads((destination / 'screening.json').read_text())
    selected = select_sample(inventory, screening['predictions'], count)
    images = destination / 'images'
    images.mkdir(exist_ok=False)
    manifest = []
    with zipfile.ZipFile(ROOT / 'dataset/C.zip') as c, zipfile.ZipFile(ROOT / 'dataset/C1.zip') as c1:
        archives = {'C.zip': c, 'C1.zip': c1}
        for index, item in enumerate(selected, 1):
            filename = f'{index:04d}_{item["sha256"][:12]}.jpg'
            source = item['sources'][0]
            data = archives[source['archive']].read(source['member'])
            if hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Archive image hash changed')
            (images / filename).write_bytes(data)
            record = {key: value for key, value in item.items() if key != 'preview'}
            record.update(file=filename, provisional_boxes=screening['predictions'][item['sha256']]['detections'],
                          human_status='unreviewed', split=None)
            manifest.append(record)
    write_json(destination / 'manifest.json', manifest)
    selected_pairs = sum(frames_are_near(left, right) for index, left in enumerate(selected) for right in selected[:index])
    source_pairs = json.loads((destination / 'provenance.json').read_text())['near_duplicate_pairs']
    write_json(destination / 'selection.json', dict(selected=len(manifest), selected_near_duplicate_pairs=selected_pairs,
        near_pair_reduction_fraction=1-selected_pairs/source_pairs if source_pairs else 0,
        candidate_tags=dict(Counter(tag for row in manifest for tag in row['candidate_tags'])),
        archives=dict(Counter(row['sources'][0]['archive'] for row in manifest)),
        selected_near_groups=len({row['near_duplicate_group'] for row in manifest}),
        leakage_groups=dict(Counter(row['leakage_group'] for row in manifest)),
        note='Candidate tags are model/geometry proxies, not class labels. No negative or positive is confirmed. Prefer visual components and directly dissimilar frames, then fill if necessary; near duplicates retain shared leakage groups.'))
    for name, expected in json.loads((destination / 'provenance.json').read_text())['archives'].items():
        if file_hash(ROOT / 'dataset' / name) != expected['sha256']:
            raise ValueError('Original archive changed')
    write_json(destination / 'groups.json', {row['leakage_group']: None for row in manifest})
    print(json.dumps(json.loads((destination / 'selection.json').read_text()), indent=2), flush=True)


# Yorug'lik yoki past kontrastning o'zi smoke kadrini chiqarib tashlamaydi; sifat faqat tanlash tartibiga ta'sir qiladi.
def quality_stage(destination):
    import cv2
    import numpy as np
    inventory = json.loads((destination / 'inventory.json').read_text())
    result = {}
    with zipfile.ZipFile(ROOT / 'dataset/C.zip') as c, zipfile.ZipFile(ROOT / 'dataset/C1.zip') as c1:
        archives = {'C.zip': c, 'C1.zip': c1}
        for index, item in enumerate(inventory):
            source = item['sources'][0]
            image = cv2.imdecode(np.frombuffer(archives[source['archive']].read(source['member']), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError('Image decode failed during quality scan')
            preview = cv2.resize(image, (640, 360))
            sharpness = float(cv2.Laplacian(preview, cv2.CV_64F).var())
            dark, bright = float((preview <= 3).mean()), float((preview >= 252).mean())
            result[item['sha256']] = dict(sharpness=sharpness, dark_fraction=dark,
                saturated_fraction=bright, quality_score=sharpness * (1 - min(.8, dark + bright)))
            if (index + 1) % 500 == 0:
                print(f'Quality inspection {index + 1}/{len(inventory)}', flush=True)
    write_json(destination / 'quality.json', result)


def main():
    parser = argparse.ArgumentParser(description='Company smoke dataset preparation; no training')
    parser.add_argument('stage', choices=('inventory', 'screen', 'quality', 'select', 'all'))
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--count', type=int, default=1000)
    args = parser.parse_args()
    destination = args.dataset.resolve()
    if not destination.is_relative_to((ROOT / 'dataset').resolve()):
        raise ValueError('Prepared dataset must stay under dataset/')
    if args.stage in ('inventory', 'all'):
        inventory_stage(destination)
    if args.stage in ('screen', 'all'):
        screen_stage(destination)
    if args.stage in ('quality', 'all'):
        quality_stage(destination)
    if args.stage in ('select', 'all'):
        select_stage(destination, args.count)


if __name__ == '__main__':
    main()
