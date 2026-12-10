# Dataset tasdig'i, autosave va YOLO eksportini faqat vaqtinchalik sun'iy test fayllarida tekshiradi.
from collections import Counter
import hashlib
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest

from tools.company_annotations import AnnotationStore, make_server, split_groups, provisional_split_groups, copy_image
from tools.prepare_company_dataset import capture_hints


def create_fixture(directory):
    images = directory / 'images'
    images.mkdir()
    rows = []
    for index in range(10):
        group = 'event_a' if index < 7 else ('event_b' if index < 9 else 'event_c')
        filename = f'{index}.jpg'
        data = f'SYNTHETIC TEST IMAGE {index}'.encode()
        (images / filename).write_bytes(data)
        rows.append(dict(file=filename, sha256=hashlib.sha256(data).hexdigest(), width=100, height=100,
                         leakage_group=group, near_duplicate_group=group,
                         provisional_boxes=[dict(xyxy=[25, 25, 75, 75], confidence=.8, class_name='smoke')],
                         candidate_tags=['test_only'], camera_hint='test', event_hint=group))
    (directory / 'manifest.json').write_text(json.dumps(rows))
    (directory / 'groups.json').write_text(json.dumps(dict(event_a=None, event_b=None, event_c=None)))


class CompanyDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='company-dataset-test-')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        create_fixture(self.directory)
        self.store = AnnotationStore(self.directory)

    def value(self, filename='0.jpg', **changes):
        value = dict(file=filename, reviewer='AUTOMATED TEST ONLY', revision=0, image_state='smoke',
                     image_checked=True, boxes=[dict(xyxy=[25, 25, 75, 75], approved=True)], attributes=['small'])
        value.update(changes)
        return value

    def confirm_groups(self):
        for group in self.store.groups:
            self.store.assign_group(dict(group=group, confirmed=True, reviewer='AUTOMATED TEST ONLY'))

    def test_provisional_and_draft_never_export(self):
        with self.assertRaisesRegex(ValueError, 'No human-approved'):
            self.store.export()
        result = self.store.save(self.value(reviewer='', image_state='', image_checked=False), draft=True)
        self.assertEqual(result['status'], 'draft')
        with self.assertRaisesRegex(ValueError, 'No human-approved'):
            self.store.export()
        reopened = AnnotationStore(self.directory)
        self.assertEqual(reopened.labels['0.jpg']['status'], 'draft')

    def test_edits_revoke_previous_approval(self):
        self.store.save(self.value())
        draft = self.store.save(self.value(revision=1), draft=True)
        self.assertEqual(draft['status'], 'draft')
        self.assertEqual(self.store.summary()['approved'], 0)
        with self.assertRaisesRegex(ValueError, 'Stale edit'):
            self.store.save(self.value(revision=1))

    def test_box_and_negative_approval_rules(self):
        for changes in (dict(boxes=[dict(xyxy=[25, 25, 75, 75], approved=False)]),
                        dict(boxes=[dict(xyxy=[25, 25, 500, 75], approved=True)]),
                        dict(boxes=[dict(xyxy=[25, 25, float('nan'), 75], approved=True)]),
                        dict(image_state='no_smoke'), dict(reviewer=''), dict(image_checked=False)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.store.save(self.value(**changes))

    def test_export_yolo_and_empty_negatives(self):
        for index in range(10):
            value = self.value(f'{index}.jpg')
            if index == 1:
                value.update(image_state='no_smoke', boxes=[], attributes=['floor'])
            self.store.save(value)
        self.confirm_groups()
        result = self.store.export()
        destination = Path(result['directory'])
        manifest = json.loads((destination / 'export_manifest.json').read_text())
        self.assertEqual(Counter(row['split'] for row in manifest), dict(train=7, val=2, test=1))
        self.assertEqual((destination / 'labels/train/1.txt').read_bytes(), b'')
        self.assertEqual((destination / 'labels/train/0.txt').read_text(), '0 0.50000000 0.50000000 0.50000000 0.50000000\n')
        self.assertTrue((destination / 'data.yaml').exists())
        for group in self.store.groups:
            self.assertEqual(len({row['split'] for row in manifest if row['group'] == group}), 1)

    def test_uncertain_excluded_and_groups_required(self):
        self.store.save(self.value(image_state='uncertain'))
        self.store.save(self.value('7.jpg'))
        with self.assertRaisesRegex(ValueError, 'independence'):
            self.store.export()
        self.confirm_groups()
        with self.assertRaisesRegex(ValueError, 'three'):
            self.store.export()

    def test_group_ratio_target_respects_indivisible_events(self):
        exact = split_groups(dict(a=70, b=20, c=10))
        self.assertEqual(exact, dict(a='train', b='val', c='test'))
        approximate = split_groups(dict(a=759, b=138, c=55, d=48))
        self.assertEqual(len(approximate), 4)
        self.assertEqual(set(approximate.values()), {'train', 'val', 'test'})
        with self.assertRaises(ValueError):
            split_groups(dict(a=10, b=20))

    def test_event_confirmation_can_be_revoked(self):
        self.confirm_groups()
        self.store.assign_group(dict(group='event_a', confirmed=False, reviewer='AUTOMATED TEST ONLY'))
        self.assertFalse(self.store.group_reviews['event_a']['confirmed'])

    def test_image_copy_remains_independent_when_edited(self):
        source = self.directory / 'images/0.jpg'
        original = source.read_bytes()
        destination = self.directory / 'copy.jpg'
        copy_image(source, destination)
        self.assertEqual(destination.read_bytes(), original)
        destination.write_bytes(b'EDITED TEST COPY')
        self.assertEqual(source.read_bytes(), original)

    def test_provisional_split_keeps_unknown_events_in_train(self):
        counts = dict(negative_day=dict(smoke=0, no_smoke=740),
                      smoke_day=dict(smoke=86, no_smoke=38),
                      older_event=dict(smoke=51, no_smoke=0),
                      unknown=dict(smoke=1, no_smoke=17))
        assignments = provisional_split_groups(counts, {'unknown'})
        self.assertEqual(assignments['unknown'], 'train')
        self.assertEqual(assignments['smoke_day'], 'val')
        self.assertEqual(assignments['negative_day'], 'train')
        self.assertEqual(assignments['older_event'], 'train')
        self.assertNotIn('test', assignments.values())

    def test_near_duplicate_group_cannot_cross_events(self):
        rows = json.loads((self.directory / 'manifest.json').read_text())
        rows[-1]['near_duplicate_group'] = rows[0]['near_duplicate_group']
        (self.directory / 'manifest.json').write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, 'Near-duplicate'):
            AnnotationStore(self.directory)

    def test_capture_hints_are_not_confirmed_labels(self):
        hint = capture_hints('20261006_172749_110219.jpg')
        self.assertEqual(hint['event_hint'], '2026-10-06')
        self.assertEqual(capture_hints('unidentified.jpg')['event_hint'], 'unknown_capture')

    def test_draft_http_endpoint(self):
        server = make_server(self.directory, 0)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
        self.addCleanup(connection.close)
        connection.request('POST', '/api/draft', json.dumps(self.value(reviewer='', image_state='')),
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read())['status'], 'draft')


if __name__ == '__main__':
    unittest.main()
