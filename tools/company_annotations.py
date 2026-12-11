# Inson tasdiqlagan smoke qutilarini lokal tahrirlaydi va YOLO formatiga ajratib eksport qiladi.
import argparse
from datetime import datetime, timezone
import json
from itertools import product
import math
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from urllib.parse import urlparse
from uuid import uuid4

from servers.smoke_detector import ROOT
from tools.prepare_company_dataset import DEFAULT_DATASET, file_hash, write_json
from tools.smoke_review import ReviewHandler

ATTRIBUTES = ('clear', 'faint', 'distant', 'small', 'floor', 'person', 'equipment', 'reflection', 'lights', 'fire_without_smoke', 'other')


# APFS nusxasi keyingi yozuvlarda mustaqil qoladi va katta rasmlarni diskda ikki marta saqlamaydi.
def copy_image(source, destination):
    if sys.platform == 'darwin':
        result = subprocess.run(['/bin/cp', '-c', str(source), str(destination)], capture_output=True)
        if result.returncode == 0:
            return
    shutil.copyfile(source, destination)


# Butun hodisa guruhlari ajratiladi; bo'linmas guruhlar sabab aniq foizlar imkonsiz bo'lishi mumkin.
def split_groups(counts):
    if len(counts) < 3:
        raise ValueError('At least three independently confirmed event groups are required for train/val/test')
    groups = sorted(counts, key=lambda key: (-counts[key], key))
    names = ('train', 'val', 'test')
    total = sum(counts.values())
    targets = (total * .7, total * .2, total * .1)
    def score(assignment):
        actual = [sum(counts[group] for group, value in zip(groups, assignment) if value == split) for split in range(3)]
        return sum((value - target) ** 2 for value, target in zip(actual, targets)) if all(actual) else float('inf')
    if len(groups) <= 10:
        assignment = min(product(range(3), repeat=len(groups)), key=score)
    else:
        assignment = [0, 1, 2]
        actual = [counts[group] for group in groups[:3]]
        for group in groups[3:]:
            split = max(range(3), key=lambda index: targets[index] - actual[index])
            assignment.append(split)
            actual[split] += counts[group]
    return {group: names[split] for group, split in zip(groups, assignment)}


# Mustaqillik tasdiqlanmaganida test bo'sh qoladi; noma'lum hodisalar faqat train ichida saqlanadi.
def provisional_split_groups(class_counts, unknown_groups):
    groups = sorted(class_counts)
    if not 2 <= len(groups) <= 20:
        raise ValueError('Provisional split requires 2 to 20 whole event groups')
    total = sum(sum(counts.values()) for counts in class_counts.values())
    best, best_score = None, float('inf')
    for choices in product(('train', 'val'), repeat=len(groups)):
        assignment = dict(zip(groups, choices))
        if any(assignment[group] != 'train' for group in unknown_groups):
            continue
        counts = {split: {state: sum(class_counts[group].get(state, 0) for group in groups if assignment[group] == split)
                          for state in ('smoke', 'no_smoke')} for split in ('train', 'val')}
        if any(not value for values in counts.values() for value in values.values()):
            continue
        # Train tutuni faqat noma'lum hodisadagi bitta kadrga tayanib qolmasin.
        if any(not any(assignment[group] == split and group not in unknown_groups and class_counts[group].get('smoke', 0)
                       for group in groups) for split in ('train', 'val')):
            continue
        score = abs(sum(counts['train'].values()) / total - .8)
        if score < best_score:
            best, best_score = assignment, score
    if best is None:
        raise ValueError('Whole groups cannot provide both classes in train and validation')
    return best


# Qutilar asl rasm koordinatalarida tekshiriladi; model confidence'i ground truthga ko'chirilmaydi.
def validate_boxes(boxes, image):
    if not isinstance(boxes, list) or len(boxes) > 300:
        raise ValueError('Invalid box list')
    result = []
    for box in boxes:
        coordinates = box.get('xyxy')
        if not isinstance(coordinates, list) or len(coordinates) != 4 or any(
                type(value) not in (int, float) or not math.isfinite(value) for value in coordinates):
            raise ValueError('Invalid box coordinates')
        x1, y1, x2, y2 = coordinates
        if not (0 <= x1 < x2 <= image['width'] and 0 <= y1 < y2 <= image['height']):
            raise ValueError('Box must be inside the image')
        result.append(dict(xyxy=coordinates, approved=box.get('approved') is True))
    return result


class AnnotationStore:
    def __init__(self, dataset=DEFAULT_DATASET):
        self.dataset = Path(dataset).resolve()
        self.training_candidates = (self.dataset / 'selection.json').exists() and 'company_smoke_v2' in self.dataset.name
        self.images = json.loads((self.dataset / 'manifest.json').read_text())
        self.by_name = {row['file']: row for row in self.images}
        self.path = self.dataset / 'annotations/progress.json'
        self.labels = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.groups = json.loads((self.dataset / 'groups.json').read_text())
        self.group_review_path = self.dataset / 'annotations/group_reviews.json'
        self.group_reviews = json.loads(self.group_review_path.read_text()) if self.group_review_path.exists() else {}
        expected_groups = {row['leakage_group'] for row in self.images}
        if set(self.groups) != expected_groups or any(split not in (None, 'train', 'val', 'test') for split in self.groups.values()):
            raise ValueError('Invalid leakage group assignments')
        components = {}
        for image in self.images:
            component = image['near_duplicate_group']
            if component in components and components[component] != image['leakage_group']:
                raise ValueError('Near-duplicate component crosses leakage groups')
            components[component] = image['leakage_group']
        self.lock = threading.Lock()
        for filename, record in self.labels.items():
            if filename not in self.by_name or record['sha256'] != self.by_name[filename]['sha256']:
                raise ValueError('Human annotation source does not match manifest')

    def payload(self):
        with self.lock:
            return dict(images=self.images, labels=self.labels, groups=self.groups, group_reviews=self.group_reviews,
                        training_candidates=self.training_candidates,
                        **self.summary())

    def summary(self):
        approved = [row for row in self.labels.values() if row['status'] == 'approved']
        return dict(total_images=len(self.images), approved=len(approved),
                    drafts=sum(row['status'] == 'draft' for row in self.labels.values()),
                    uncertain=sum(row['status'] == 'uncertain' for row in self.labels.values()),
                    unreviewed=len(self.images) - len(self.labels),
                    human_class_balance={state: sum(row['image_state'] == state for row in approved) for state in ('smoke', 'no_smoke')},
                    human_attributes={name: sum(name in row.get('attributes', []) for row in approved) for name in ATTRIBUTES})

    def _atomic_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        write_json(temporary, value)
        temporary.replace(path)

    # Tasdiq faqat reviewer, tekshirilgan rasm va har quti uchun aniq approvaldan keyin beriladi.
    def save(self, value, draft=False):
        image = self.by_name.get(value.get('file'))
        if image is None:
            raise ValueError('Unknown image')
        reviewer = value.get('reviewer')
        if not isinstance(reviewer, str) or len(reviewer) > 100 or (not draft and not reviewer.strip()):
            raise ValueError('Enter reviewer name')
        state = value.get('image_state')
        if state not in ('smoke', 'no_smoke', 'uncertain') and not (draft and state in (None, '')):
            raise ValueError('Choose smoke, no smoke or uncertain')
        boxes = validate_boxes(value.get('boxes'), image)
        attributes = value.get('attributes', [])
        if not isinstance(attributes, list) or any(item not in ATTRIBUTES for item in attributes):
            raise ValueError('Invalid human annotation attributes')
        if not draft and value.get('image_checked') is not True:
            raise ValueError('Check the entire original image before saving')
        if not draft and state == 'smoke' and (not boxes or not all(box['approved'] for box in boxes)):
            raise ValueError('Smoke images require explicitly approved boxes')
        if not draft and state == 'no_smoke' and boxes:
            raise ValueError('Delete every provisional box before approving a negative image')
        if file_hash(self.dataset / 'images' / image['file']) != image['sha256']:
            raise ValueError('Image integrity changed')
        with self.lock:
            previous = self.labels.get(image['file'], {})
            if value.get('revision', 0) != previous.get('revision', 0):
                raise ValueError('Stale edit; reload this image')
            record = dict(file=image['file'], sha256=image['sha256'], image_state=state, boxes=boxes,
                          reviewer=reviewer.strip(), image_checked=value.get('image_checked') is True, attributes=attributes,
                          status='draft' if draft else ('uncertain' if state == 'uncertain' else 'approved'),
                          revision=previous.get('revision', 0) + 1,
                          reviewed_at=datetime.now(timezone.utc).isoformat())
            updated = {**self.labels, image['file']: record}
            self._atomic_json(self.path, updated)
            self.labels = updated
            self._atomic_json(self.dataset / 'annotation_progress.json', self.summary())
            return record

    def assign_group(self, value):
        group, reviewer = value.get('group'), value.get('reviewer')
        if group not in self.groups or type(value.get('confirmed')) is not bool or not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError('Confirm event independence and enter reviewer name')
        with self.lock:
            updated = {**self.group_reviews, group: dict(confirmed=value['confirmed'], reviewer=reviewer.strip(), reviewed_at=datetime.now(timezone.utc).isoformat())}
            self._atomic_json(self.group_review_path, updated)
            self.group_reviews = updated
            return self.group_reviews

    # Faqat approved rasmlar eksport qilinadi; negativ label bo'sh, uncertain rasmlar tashlab ketiladi.
    def export(self, provisional=False):
        if self.training_candidates:
            raise ValueError('V2 candidates require a separate reviewed training merge; export is disabled here')
        with self.lock:
            approved = [row for row in self.labels.values() if row['status'] == 'approved']
            if not approved:
                raise ValueError('No human-approved images yet; provisional labels cannot be exported')
            counts = {}
            for label in approved:
                group = self.by_name[label['file']]['leakage_group']
                counts[group] = counts.get(group, 0) + 1
            if provisional:
                class_counts = {group: dict(smoke=0, no_smoke=0) for group in counts}
                unknown_groups = set()
                for label in approved:
                    image = self.by_name[label['file']]
                    class_counts[image['leakage_group']][label['image_state']] += 1
                    if not image.get('event_hint') or image['event_hint'] == 'unknown_capture':
                        unknown_groups.add(image['leakage_group'])
                assignments = provisional_split_groups(class_counts, unknown_groups)
            else:
                if any(not self.group_reviews.get(group, {}).get('confirmed') for group in counts):
                    raise ValueError('Confirm the camera/event independence of every approved leakage group before splitting')
                assignments = split_groups(counts)
            export_id = uuid4().hex
            destination = self.dataset / 'exports' / ('.pending_' + export_id)
            for kind in ('images', 'labels'):
                for split in ('train', 'val', 'test'):
                    (destination / kind / split).mkdir(parents=True, exist_ok=True)
            exported = []
            for label in approved:
                image = self.by_name[label['file']]
                if label['image_state'] not in ('smoke', 'no_smoke') or not label.get('reviewer') or label.get('image_checked') is not True:
                    raise ValueError('Export requires explicit human approval')
                if file_hash(self.dataset / 'images' / image['file']) != image['sha256']:
                    raise ValueError('Image integrity changed; export stopped')
                split = assignments[image['leakage_group']]
                image_folder, label_folder = destination / 'images' / split, destination / 'labels' / split
                image_folder.mkdir(parents=True, exist_ok=True)
                label_folder.mkdir(parents=True, exist_ok=True)
                copy_image(self.dataset / 'images' / image['file'], image_folder / image['file'])
                lines = []
                boxes = validate_boxes(label['boxes'], image)
                if label['image_state'] == 'no_smoke' and boxes:
                    raise ValueError('Negative label contains boxes')
                if label['image_state'] == 'smoke' and (not boxes or not all(box['approved'] for box in boxes)):
                    raise ValueError('Unapproved positive boxes')
                for box in boxes:
                    x1, y1, x2, y2 = box['xyxy']
                    values = ((x1 + x2) / 2 / image['width'], (y1 + y2) / 2 / image['height'],
                              (x2 - x1) / image['width'], (y2 - y1) / image['height'])
                    lines.append('0 ' + ' '.join(f'{value:.8f}' for value in values))
                (label_folder / (Path(image['file']).stem + '.txt')).write_text('\n'.join(lines) + ('\n' if lines else ''))
                exported.append(dict(file=image['file'], group=image['leakage_group'], split=split,
                                     state=label['image_state'], revision=label['revision'], sha256=image['sha256'],
                                     reviewer=label['reviewer'], reviewed_at=label['reviewed_at']))
            (destination / 'classes.txt').write_text('smoke\n')
            write_json(destination / 'export_manifest.json', exported)
            split_counts = {split: sum(row['split'] == split for row in exported) for split in ('train', 'val', 'test')}
            class_balance = {split: {state: sum(row['split'] == split and row['state'] == state for row in exported)
                                   for state in ('smoke', 'no_smoke')} for split in ('train', 'val', 'test')}
            write_json(destination / 'split_report.json', dict(target=dict(train=.8, val=.2, test=0) if provisional else dict(train=.70, val=.20, test=.10), images=split_counts,
                achieved={split: count/len(exported) for split, count in split_counts.items()},
                class_balance=class_balance, provisional=provisional, independent_test_available=not provisional,
                groups=assignments, note='Whole groups are indivisible. Provisional validation is not an independently verified test.' if provisional else 'Whole groups are indivisible; achieved ratios may differ from target. Do not move individual frames between splits.'))
            partitions = {row['split'] for row in exported}
            if {'train', 'val'} <= partitions and 'unsplit' not in partitions:
                # Dataset ildizi YAML joylashuvidan olinadi; ZIP boshqa kompyuterda ham ochiladi.
                yaml = 'train: images/train\nval: images/val\n'
                if 'test' in partitions:
                    yaml += 'test: images/test\n'
                elif provisional:
                    yaml += 'test: null\n'
                (destination / 'data.yaml').write_text(yaml + 'names:\n  0: smoke\n')
            completed = destination.with_name(export_id)
            destination.rename(completed)
            return dict(directory=str(completed.relative_to(ROOT)) if completed.is_relative_to(ROOT) else str(completed),
                        images=len(exported), splits=sorted(partitions), split_counts=split_counts, class_balance=class_balance,
                        note='Human-approved images; provisional train/val only, independent test empty.' if provisional else 'Only approved annotations exported; whole independent groups target 70/20/10.')


class AnnotationHandler(ReviewHandler):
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
            self.send_data((Path(__file__).parent / 'annotation_ui' / name).read_bytes(), mime)
            return
        parts = route.strip('/').split('/')
        if len(parts) == 2 and parts[0] == 'images' and parts[1].isdigit():
            index = int(parts[1])
            if index < len(self.server.store.images):
                row = self.server.store.images[index]
                self.send_data((self.server.store.dataset / 'images' / row['file']).read_bytes(), 'image/jpeg')
                return
        self.send_data(dict(error='Not found'), status=404)

    def do_POST(self):
        routes = {'/api/labels': self.server.store.save, '/api/draft': lambda value: self.server.store.save(value, draft=True), '/api/groups': self.server.store.assign_group,
                  '/api/export': lambda value: self.server.store.export()}
        if not self.local_request() or self.path not in routes or self.headers.get('Content-Type') != 'application/json':
            self.send_data(dict(error='Invalid local JSON request'), status=403)
            return
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 100000:
                raise ValueError('Invalid request size')
            value = json.loads(self.rfile.read(length))
            self.send_data(routes[self.path](value))
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            self.send_data(dict(error=str(error)), status=400)


def make_server(dataset=DEFAULT_DATASET, port=51410):
    store = AnnotationStore(dataset)
    server = ThreadingHTTPServer(('127.0.0.1', port), AnnotationHandler)
    server.store = store
    return server


def main():
    parser = argparse.ArgumentParser(description='Human-only approval and YOLO export; no training')
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--port', type=int, default=51410)
    args = parser.parse_args()
    with make_server(args.dataset, args.port) as server:
        print(f'Open http://127.0.0.1:{server.server_port}; provisional boxes are NOT ground truth', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
