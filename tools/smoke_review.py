# Inson tasdiqlaydigan lokal smoke ko'rigi va confidence solishtirish interfeysini ishga tushiradi.
import argparse
import hashlib
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
from urllib.parse import urlparse

from servers.smoke_detector import ROOT, select_smoke_detections

THRESHOLDS = (.20, .30, .40, .50)
CATEGORIES = ('floor', 'reflection', 'person', 'equipment', 'background', 'other')
OUTPUT = ROOT / 'output/smoke_false_positive_review'


class ReviewStore:
    def __init__(self, output=OUTPUT):
        self.output = output
        self.path = output / 'human_labels.json'
        self.lock = threading.Lock()
        manifest = json.loads((ROOT / 'output/model_comparison/sample_manifest.json').read_text())
        self.manifest = {item['file']: item for item in manifest}
        rows = json.loads((ROOT / 'output/model_c_integration/predictions_960.json').read_text())
        self.images = []
        for row in rows:
            if row['round'] != 1:
                continue
            source = self.manifest[row['file']]
            self.images.append(dict(file=row['file'], width=source['width'], height=source['height'],
                                    sha256=source['sha256'], detections=row['detections'],
                                    annotated_image=row['annotated_image']))
        self.labels = json.loads(self.path.read_text()) if self.path.exists() else {}
        for filename, label in self.labels.items():
            if label['sha256'] != self.manifest[filename]['sha256']:
                raise ValueError('Saved labels do not match the source images')
            row = next(item for item in self.images if item['file'] == filename)
            if label.get('prediction_sha256') != self.prediction_hash(row):
                raise ValueError('Saved labels do not match the reviewed predictions')

    @staticmethod
    def prediction_hash(image):
        return hashlib.sha256(json.dumps(image['detections'], sort_keys=True).encode()).hexdigest()

    def payload(self):
        with self.lock:
            return dict(images=self.images, labels=self.labels, thresholds=threshold_summary(self.images),
                        categories=CATEGORIES, confirmed_images=sum(x['status'] == 'confirmed' for x in self.labels.values()),
                        metrics=None, metrics_note='Accuracy remains pending independent human-confirmed ground truth; this is a calibration review set.')

    # Faqat foydalanuvchi yuborgan aniq qaror va qutilar label sifatida saqlanadi.
    def save(self, value):
        filename = value['file']
        image = next((item for item in self.images if item['file'] == filename), None)
        if image is None:
            raise ValueError('Unknown image')
        reviewer = value.get('reviewer')
        if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 100:
            raise ValueError('Enter a reviewer name')
        reviews = value.get('reviews')
        if not isinstance(reviews, list) or len(reviews) != len(image['detections']):
            raise ValueError('Review every detection, including hidden low-confidence boxes')
        for index, review in enumerate(reviews):
            if review.get('id') != index or review.get('decision') not in ('true_smoke', 'false_positive', 'uncertain'):
                raise ValueError('Choose True Smoke, False Positive or Uncertain for each detection')
            if review.get('category') not in (*CATEGORIES, ''):
                raise ValueError('Invalid category')
            if review['decision'] == 'false_positive' and not review['category']:
                raise ValueError('Select a category for every false positive')
        missed = value.get('missed_boxes', [])
        if not isinstance(missed, list) or len(missed) > 100:
            raise ValueError('Invalid missed boxes')
        for box in missed:
            if not isinstance(box, list) or len(box) != 4 or any(type(x) not in (int, float) or not math.isfinite(x) for x in box):
                raise ValueError('Invalid box coordinates')
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= image['width'] and 0 <= y1 < y2 <= image['height']):
                raise ValueError('Missed box must be inside the original image')
        if value.get('image_checked') is not True:
            raise ValueError('Confirm that you checked the original image for missed smoke')
        with self.lock:
            previous = self.labels.get(filename, {})
            if value.get('revision', 0) != previous.get('revision', 0):
                raise ValueError('This image changed in another tab; reload before saving')
            record = dict(file=filename, sha256=image['sha256'], reviewer=reviewer.strip(),
                          prediction_sha256=self.prediction_hash(image),
                          status='reviewed_uncertain' if any(r['decision'] == 'uncertain' for r in reviews) else 'confirmed',
                          reviews=[dict(id=r['id'], decision=r['decision'], category=r['category']) for r in reviews],
                          missed_boxes=missed, image_checked=True, revision=previous.get('revision', 0) + 1,
                          reviewed_at=datetime.now(timezone.utc).isoformat())
            updated = {**self.labels, filename: record}
            self.output.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix('.tmp')
            temporary.write_text(json.dumps(updated, indent=2) + '\n', encoding='utf-8')
            temporary.replace(self.path)
            self.labels = updated
            return record


def threshold_summary(images):
    return [dict(threshold=threshold,
                 boxes=sum(len(select_smoke_detections(row['detections'], threshold)) for row in images),
                 images=sum(bool(select_smoke_detections(row['detections'], threshold)) for row in images))
            for threshold in THRESHOLDS]


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, data, content_type='application/json', status=200):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    # Faqat loopback Host/Origin so'rovlari qabul qilinadi; boshqa sayt label yozolmaydi.
    def local_request(self):
        allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        host = self.headers.get('Host')
        origin = self.headers.get('Origin')
        return host in allowed and (origin is None or origin == f'http://{host}')

    def do_GET(self):
        if not self.local_request():
            self.send_data(dict(error='Local requests only'), status=403)
            return
        route = urlparse(self.path).path
        if route == '/api/data':
            self.send_data(self.server.store.payload())
            return
        assets = {'/': ('index.html', 'text/html'), '/app.js': ('app.js', 'text/javascript'), '/style.css': ('style.css', 'text/css')}
        if route in assets:
            name, mime = assets[route]
            self.send_data((Path(__file__).parent / 'review_ui' / name).read_bytes(), mime)
            return
        parts = route.strip('/').split('/')
        if len(parts) == 3 and parts[0] == 'images' and parts[1].isdigit():
            index = int(parts[1])
            if index < len(self.server.store.images) and parts[2] in ('original', 'annotated'):
                row = self.server.store.images[index]
                path = ROOT / ('output/model_comparison/images/' + row['file'] if parts[2] == 'original' else row['annotated_image'])
                self.send_data(path.read_bytes(), 'image/jpeg' if parts[2] == 'original' else 'image/png')
                return
        self.send_data(dict(error='Not found'), status=404)

    def do_POST(self):
        if not self.local_request() or self.path != '/api/labels' or self.headers.get('Content-Type') != 'application/json':
            self.send_data(dict(error='Invalid local JSON request'), status=403)
            return
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 65536:
                raise ValueError('Invalid request size')
            value = json.loads(self.rfile.read(length))
            self.send_data(self.server.store.save(value))
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            self.send_data(dict(error=str(error)), status=400)


def make_server(port=51400, store=None):
    server = ThreadingHTTPServer(('127.0.0.1', port), ReviewHandler)
    server.store = store if store is not None else ReviewStore()
    return server


def main():
    parser = argparse.ArgumentParser(description='Local human smoke review; no automatic ground truth')
    parser.add_argument('--port', type=int, default=51400)
    args = parser.parse_args()
    with make_server(args.port) as server:
        print(f'Open http://127.0.0.1:{server.server_port} — labels save locally only after review', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
