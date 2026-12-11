# Ikki modelni ishlatilmagan kadrlarda solishtiradi va inson fikrini mahalliy saqlaydi.
import argparse
from collections import defaultdict, deque
from dataclasses import replace
from datetime import datetime
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import statistics
import zipfile

from servers.smoke_detector import DetectionSettings, ROOT, SmokeDetector
from tools.prepare_company_dataset import DEFAULT_DATASET, candidate_tags, frames_are_near

OUT = ROOT / 'output/finetune_comparison'
BEST = 'output/model_c_finetune/full/weights/best.pt'
THRESHOLDS = ('0.10', '0.15', '0.20')
ASSESSMENTS = ('', 'correct', 'false positive', 'missed smoke', 'both', 'uncertain')
BEST_HASH = '53c3b96cb08f6bedd097c0ac7536cbf9cf0b42571e60a6e1d9ae126cf7a0995c'


class FineTunedDetector(SmokeDetector):
    # Bu tajribada faqat mahalliy treningdan chiqqan checkpoint yuklanadi.
    def _load_model(self):
        self._verify_checkpoint()
        model = self.yolo(str(self.weights), task='detect')
        if model.names != {0: 'smoke'}:
            raise ValueError('Unexpected fine-tuned class mapping')
        return model

    def _verify_checkpoint(self):
        with self.weights.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != BEST_HASH:
                raise ValueError('Unexpected fine-tuned checkpoint hash')


def capture_time(row):
    stamp = row['captured_at_hint']
    return datetime.fromisoformat(stamp).timestamp() if stamp else None


# Bevosita o'xshash kadrlar chiqariladi, guruh va vaqt bog'liqligi hisobotda qoladi.
def select():
    inventory = json.loads((DEFAULT_DATASET / 'inventory.json').read_text())
    with zipfile.ZipFile(ROOT.parent / 'company_smoke_v1_YOLO.zip') as archive:
        used = {row['sha256'] for row in json.loads(archive.read('export_manifest.json'))}
    training = [row for row in inventory if row['sha256'] in used]
    if len(training) != 933:
        raise ValueError('Could not match all exported images')
    by_camera = defaultdict(list)
    for row in training:
        stamp = capture_time(row)
        if stamp is not None:
            by_camera[row['camera_hint']].append(stamp)
    screening = json.loads((DEFAULT_DATASET / 'screening.json').read_text())['predictions']
    buckets = defaultdict(deque)
    related = []
    for row in sorted(inventory, key=lambda item: item['sha256']):
        if row['sha256'] in used:
            continue
        stamp = capture_time(row)
        distance = min((abs(stamp - old) for old in by_camera[row['camera_hint']]), default=float('inf')) if stamp is not None else 0
        boxes = screening[row['sha256']]['detections']
        tags = candidate_tags(row, boxes)
        neighbors = [old for old in training if frames_are_near(row, old)]
        row = dict(row, tags=tags, near_export=len(neighbors), separation_seconds=distance if distance != float('inf') else None)
        period = (row['captured_at_hint'] or 'unknown')[:15]
        if neighbors:
            related.append(row)
        else:
            buckets[(distance < 60, row['sources'][0]['archive'], tuple(tags), period,
                     int(row['brightness']//40))].append(row)
    selected, pixels = [], set()
    for close in (False, True):
        queues = [queue for key, queue in sorted(buckets.items()) if key[0] == close]
        while any(queues) and len(selected) < 100:
            for queue in queues:
                if not queue:
                    continue
                row = queue.popleft()
                if row['pixel_sha256'] in pixels or any(frames_are_near(row, old) for old in selected):
                    continue
                selected.append(row)
                pixels.add(row['pixel_sha256'])
                if len(selected) == 100:
                    break
    # Yetarli mustaqil kadr yo'q; eng kam yaqin qo'shnili nomzodlar alohida belgilanadi.
    for row in sorted(related, key=lambda item: item['near_export']):
        if len(selected) == 100:
            break
        if row['pixel_sha256'] not in pixels and not any(frames_are_near(row, old) for old in selected):
            selected.append(row)
            pixels.add(row['pixel_sha256'])
    if len(selected) != 100:
        raise ValueError(f'Only {len(selected)} sufficiently distinct unseen images')
    return selected


def save_json(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2), encoding='utf-8')
    pending.replace(path)


# Har ikkala modelga bir xil dekodlangan kadr va parametrlar beriladi.
def compare():
    rows = select()
    OUT.mkdir(parents=True, exist_ok=True)
    settings = DetectionSettings(imgsz=960, annotation_directory=str(OUT / 'images'))
    detectors = {'original': SmokeDetector(settings),
                 'finetuned': FineTunedDetector(replace(settings, weights=BEST))}
    first = detectors['original']
    results = []
    with zipfile.ZipFile(ROOT / 'dataset/C.zip') as c, zipfile.ZipFile(ROOT / 'dataset/C1.zip') as c1:
        archives = {'C.zip': c, 'C1.zip': c1}
        for row in rows:
            source = row['sources'][0]
            data = archives[source['archive']].read(source['member'])
            if hashlib.sha256(data).hexdigest() != row['sha256']:
                raise ValueError('Archive image does not match inventory')
            image = first.cv2.imdecode(first.np.frombuffer(data, dtype='uint8'), first.cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Could not decode {source["member"]}')
            if not results:
                for detector in detectors.values():
                    detector.predict(image)
            raw = OUT / 'images' / f'{row["sha256"]}.jpg'
            raw.parent.mkdir(exist_ok=True)
            raw.write_bytes(data)
            entry = dict(id=row['sha256'], filename=source['member'], archive=source['archive'],
                         original_image=raw.name, tags=row['tags'], group=row['leakage_group'],
                         separation_seconds=row['separation_seconds'], near_export=row['near_export'])
            for name, detector in detectors.items():
                result = detector.predict(image)
                if result['device'] != first.device or result['cpu_fallback']:
                    raise RuntimeError('Inference device changed; paired timing is invalid')
                annotation, _ = detector.save_annotation(image, result['detections'])
                entry[name] = dict(result, image=Path(annotation).name)
            results.append(entry)
            if len(results) % 10 == 0:
                print(f'Compared {len(results)}/100 on {first.device}', flush=True)
    save_json(OUT / 'results.json', dict(imgsz=960, confidence=.20, iou=.45, device=first.device,
              independent_test=False, finetuned_sha256=BEST_HASH, images=results))
    for name in detectors:
        print(name, 'median ms', statistics.median(row[name]['latency_ms'] for row in results), flush=True)


# Har uch chegara bir xil kadrlarda alohida o'lchanadi; fayllar qayta chizilmaydi.
def sweep():
    comparison = json.loads((OUT / 'results.json').read_text())
    detector = FineTunedDetector(DetectionSettings(weights=BEST, imgsz=960))
    rows = comparison['images']
    predictions = {}
    for index, row in enumerate(rows):
        source = (OUT / 'images' / row['original_image']).read_bytes()
        if hashlib.sha256(source).hexdigest() != row['id']:
            raise ValueError('Comparison image hash changed')
        image = detector.cv2.imdecode(detector.np.frombuffer(source, dtype='uint8'),
                                     detector.cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Comparison image cannot be decoded')
        height, width = image.shape[:2]
        results = {}
        # Navbatni aylantirib, birinchi yoki oxirgi inference ta'sirini kamaytiramiz.
        for offset in range(len(THRESHOLDS)):
            threshold = THRESHOLDS[(index + offset) % len(THRESHOLDS)]
            detector.settings = replace(detector.settings, confidence=float(threshold))
            if index == 0:
                detector.predict(image)
            result = detector.predict(image)
            if result['cpu_fallback']:
                raise RuntimeError('Inference device changed during threshold sweep')
            results[threshold] = result
        predictions[row['id']] = dict(width=width, height=height, results=results)
    summary = {}
    for threshold in THRESHOLDS:
        runs = [row['results'][threshold] for row in predictions.values()]
        scores = [box['confidence'] for run in runs for box in run['detections']]
        summary[threshold] = dict(boxes=len(scores), images=sum(bool(run['detections']) for run in runs),
                                  confidence_median=statistics.median(scores) if scores else None,
                                  confidence_range=[min(scores), max(scores)] if scores else None,
                                  latency_ms=statistics.median(run['latency_ms'] for run in runs))
    save_json(OUT / 'thresholds.json', dict(imgsz=960, iou=.45, device=detector.device,
              checkpoint_sha256=BEST_HASH, images=predictions, summary=summary))
    print(json.dumps(summary, indent=2), flush=True)


def serve(port):
    results = json.loads((OUT / 'results.json').read_text())
    ids = {row['id'] for row in results['images']}
    allowed = {row[key]['image'] for row in results['images'] for key in ('original', 'finetuned')}
    allowed.update(row['original_image'] for row in results['images'])
    def reviews(review_path):
        return json.loads(review_path.read_text()) if review_path.exists() else {}

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, content_type):
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.partition('?')[0] == '/':
                self.send(Path(__file__).with_suffix('.html').read_bytes(), 'text/html; charset=utf-8')
            elif self.path == '/data':
                threshold_file = OUT / 'thresholds.json'
                thresholds = json.loads(threshold_file.read_text()) if threshold_file.exists() else None
                payload = dict(results=results, reviews=reviews(OUT / 'reviews.json'),
                               thresholds=thresholds,
                               threshold_reviews=reviews(OUT / 'threshold_reviews.json'))
                self.send(json.dumps(payload).encode(), 'application/json')
            elif self.path.startswith('/images/') and self.path[8:] in allowed:
                file = OUT / 'images' / self.path[8:]
                self.send(file.read_bytes(), 'image/png' if file.suffix == '.png' else 'image/jpeg')
            else:
                self.send_error(404)

        # Faqat tanlangan rasmga tegishli inson izohi diskka atomik yoziladi.
        def do_POST(self):
            if self.path not in ('/review', '/threshold-review') or self.headers.get('Origin') != f'http://127.0.0.1:{port}':
                return self.send_error(403)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 16000:
                    raise ValueError()
                record = json.loads(self.rfile.read(size))
                key = record.pop('id')
                threshold_mode = self.path == '/threshold-review'
                names = THRESHOLDS if threshold_mode else ('original', 'finetuned')
                if key not in ids or record.keys() != {'truth', 'category', 'notes', *names}:
                    raise ValueError()
                if record['truth'] not in ('', 'smoke', 'no smoke', 'uncertain'):
                    raise ValueError()
                for name in names:
                    if record[name] not in ASSESSMENTS:
                        raise ValueError()
                if record['category'] not in ('', 'clear smoke', 'faint smoke', 'distant smoke',
                                              'person', 'floor', 'reflection', 'equipment',
                                              'other negative', 'other'):
                    raise ValueError()
                if not isinstance(record['notes'], str):
                    raise ValueError()
            except (AttributeError, KeyError, TypeError, ValueError):
                return self.send_error(400)
            review_path = OUT / ('threshold_reviews.json' if threshold_mode else 'reviews.json')
            saved = reviews(review_path)
            saved[key] = record
            save_json(review_path, saved)
            self.send(b'{}', 'application/json')

    with HTTPServer(('127.0.0.1', port), Handler) as server:
        print(f'http://127.0.0.1:{port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('select', 'compare', 'sweep', 'serve'))
    parser.add_argument('--port', type=int, default=51402)
    args = parser.parse_args()
    if args.action == 'select':
        rows = select()
        print(len(rows), sum(not row['near_export'] for row in rows))
    elif args.action == 'compare':
        compare()
    elif args.action == 'sweep':
        sweep()
    else:
        serve(args.port)
