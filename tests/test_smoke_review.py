# Lokal review qarorlari faqat aniq inson amali bilan saqlanishini vaqtinchalik test fayllarida tekshiradi.
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest

from servers.smoke_detector import select_smoke_detections
from tools.smoke_review import ReviewStore, make_server, threshold_summary


class ReviewTests(unittest.TestCase):
    def setUp(self):
        try:
            self.temporary = tempfile.TemporaryDirectory(prefix='smoke-review-test-')
            self.addCleanup(self.temporary.cleanup)
            self.store = ReviewStore(Path(self.temporary.name))
        except FileNotFoundError:
            self.skipTest('Local review fixtures unavailable')
        self.image = next(row for row in self.store.images if row['detections'])

    def submission(self, **changes):
        value = dict(file=self.image['file'], reviewer='AUTOMATED TEST ONLY', revision=0, image_checked=True,
                     reviews=[dict(id=i, decision='false_positive', category='background') for i in range(len(self.image['detections']))],
                     missed_boxes=[])
        value.update(changes)
        return value

    def test_no_automatic_labels_or_metrics(self):
        self.assertFalse(self.store.path.exists())
        self.assertIsNone(self.store.payload()['metrics'])
        self.assertEqual(self.store.payload()['labels'], {})

    def test_explicit_decisions_persist_and_reopen(self):
        record = self.store.save(self.submission(missed_boxes=[[1, 2, 20, 30]]))
        self.assertEqual(record['status'], 'confirmed')
        reopened = ReviewStore(Path(self.temporary.name))
        self.assertEqual(reopened.labels[self.image['file']]['missed_boxes'], [[1, 2, 20, 30]])

    def test_uncertain_is_not_confirmed(self):
        value = self.submission()
        value['reviews'][0]['decision'] = 'uncertain'
        self.assertEqual(self.store.save(value)['status'], 'reviewed_uncertain')

    def test_invalid_and_stale_submissions(self):
        for changes in (dict(reviewer=''), dict(image_checked=False), dict(reviews=[]),
                        dict(missed_boxes=[[0, 0, 99999, 99999]]), dict(missed_boxes=[[0, 0, float('nan'), 3]])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.store.save(self.submission(**changes))
        self.store.save(self.submission())
        with self.assertRaisesRegex(ValueError, 'another tab'):
            self.store.save(self.submission())

    def test_local_http_and_origin_validation(self):
        server = make_server(0, self.store)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
        self.addCleanup(connection.close)
        connection.request('GET', '/api/data')
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(len(json.loads(response.read())['images']), 60)
        connection.request('POST', '/api/labels', body=json.dumps(self.submission()),
                           headers={'Content-Type': 'application/json', 'Origin': 'http://untrusted.invalid'})
        response = connection.getresponse()
        self.assertEqual(response.status, 403)
        response.read()
        self.assertFalse(self.store.path.exists())

    def test_thresholds_do_not_add_geometry_masks(self):
        boxes = [dict(class_name='smoke', confidence=.21, xyxy=[0, 0, 1920, 1080]),
                 dict(class_name='smoke', confidence=.5, xyxy=[0, 0, 20, 20]),
                 dict(class_name='fire', confidence=.9, xyxy=[1, 1, 3, 3])]
        self.assertEqual(len(select_smoke_detections(boxes, .2)), 2)
        self.assertEqual(len(select_smoke_detections(boxes, .5)), 1)
        summary = threshold_summary([dict(detections=boxes)])
        self.assertEqual([row['boxes'] for row in summary], [2, 1, 1, 1])


if __name__ == '__main__':
    unittest.main()
