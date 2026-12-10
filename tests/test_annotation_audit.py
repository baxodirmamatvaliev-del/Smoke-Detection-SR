# Asl qo'l qutilari va o'chirishlar audit, bulk tasdiq va ZIPda saqlanishini sun'iy fayllarda tekshiradi.
import copy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from tests.test_company_dataset import create_fixture
from tools.annotation_audit import audit, confirm_plan, geometry_hash, package_dataset, recover_browser_snapshot
from tools.company_annotations import AnnotationStore


class AnnotationAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='annotation-audit-test-')
        self.addCleanup(temporary.cleanup)
        self.dataset = Path(temporary.name)
        create_fixture(self.dataset)
        store = AnnotationStore(self.dataset)
        for index in range(9):
            boxes = [dict(xyxy=[1.25, 23.5, 54.75, 67.875], approved=False)] if index == 0 else []
            store.save(dict(file=f'{index}.jpg', reviewer='', image_state='', image_checked=False,
                            boxes=boxes, revision=0), draft=True)
        self.before = (self.dataset / 'annotations/progress.json').read_bytes()
        self.original = copy.deepcopy(store.labels)
        self.summary, self.plan = audit(self.dataset)
        self.plan_path = Path(self.plan['backup']) / 'confirmation_plan.json'

    def test_audit_is_byte_preserving_and_reports_missing(self):
        self.assertEqual(self.summary['saved_drafts'], 9)
        self.assertEqual(self.summary['empty_box_lists'], 8)
        self.assertEqual(self.summary['missing'], 1)
        self.assertEqual(self.summary['errors'], [])
        self.assertEqual((self.dataset / 'annotations/progress.json').read_bytes(), self.before)
        self.assertEqual((Path(self.plan['backup']) / 'annotations/progress.json').read_bytes(), self.before)

    def test_confirmation_is_explicit(self):
        with self.assertRaises(ValueError):
            confirm_plan(self.dataset, self.plan_path, 'TEST ONLY')
        self.assertEqual((self.dataset / 'annotations/progress.json').read_bytes(), self.before)

    def test_saved_geometry_and_deletions_survive_bulk_confirmation(self):
        result = confirm_plan(self.dataset, self.plan_path, 'TEST ONLY', confirm_reviewed=True)
        updated = AnnotationStore(self.dataset).labels
        self.assertNotIn('9.jpg', updated)
        self.assertEqual(geometry_hash(updated), geometry_hash(self.original))
        self.assertEqual(updated['1.jpg']['boxes'], [])
        self.assertEqual(updated['0.jpg']['boxes'][0]['xyxy'], [1.25, 23.5, 54.75, 67.875])
        self.assertEqual(updated['0.jpg']['status'], 'approved')
        self.assertEqual(result['missing_excluded'], 1)
        self.assertTrue(result['saved_geometry_preserved'])

    def test_missing_inclusion_requires_separate_opt_in(self):
        confirm_plan(self.dataset, self.plan_path, 'TEST ONLY', True, True, True)
        updated = AnnotationStore(self.dataset).labels
        self.assertEqual(len(updated), 10)
        self.assertEqual(updated['9.jpg']['boxes'][0]['xyxy'], [25, 25, 75, 75])
        self.assertIn('missing draft', updated['9.jpg']['confirmation_basis'])
        self.assertEqual(geometry_hash({name: updated[name] for name in self.original}), geometry_hash(self.original))

    def test_stale_source_is_never_overwritten(self):
        path = self.dataset / 'annotations/progress.json'
        changed = json.loads(path.read_text())
        changed['0.jpg']['boxes'][0]['xyxy'][0] = 2.75
        path.write_text(json.dumps(changed))
        expected = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'Source changed'):
            confirm_plan(self.dataset, self.plan_path, 'TEST ONLY', True)
        self.assertEqual(path.read_bytes(), expected)

    def test_package_rejects_partial_confirmation(self):
        confirm_plan(self.dataset, self.plan_path, 'TEST ONLY', True)
        target = self.dataset / 'output.zip'
        with self.assertRaisesRegex(ValueError, 'Every image'):
            package_dataset(self.dataset, target)
        self.assertFalse(target.exists())

    def test_verified_portable_zip_and_empty_negative_labels(self):
        confirm_plan(self.dataset, self.plan_path, 'TEST ONLY', True, True, True)
        target = self.dataset / 'reviewed.zip'
        result = package_dataset(self.dataset, target)
        self.assertTrue(result['verified'])
        self.assertEqual(result['images'], 10)
        with zipfile.ZipFile(target) as archive:
            yaml = archive.read('data.yaml').decode()
            self.assertNotIn('path:', yaml)
            self.assertNotIn('.pending_', yaml)
            self.assertIn('train: images/train', yaml)
            self.assertEqual(archive.read('labels/train/1.txt'), b'')
            values = list(map(float, archive.read('labels/train/0.txt').decode().split()[1:]))
            recovered = [(values[0]-values[2]/2)*100, (values[1]-values[3]/2)*100,
                         (values[0]+values[2]/2)*100, (values[1]+values[3]/2)*100]
            for actual, expected in zip(recovered, self.original['0.jpg']['boxes'][0]['xyxy']):
                self.assertAlmostEqual(actual, expected, places=5)
        original_zip = target.read_bytes()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            package_dataset(self.dataset, target)
        self.assertEqual(target.read_bytes(), original_zip)

    def test_browser_recovery_restores_only_missing_valid_drafts(self):
        image = AnnotationStore(self.dataset).by_name['9.jpg']
        snapshot = dict(origin='http://127.0.0.1:51410', localStorage={}, sessionStorage={},
                        working=dict(file='9.jpg', sha256=image['sha256'], dirty=True,
                                     boxes=[dict(xyxy=[2.5, 3, 40, 50], approved=False)]))
        path = self.dataset / 'browser.json'
        path.write_text(json.dumps(snapshot))
        result = recover_browser_snapshot(self.dataset, path)
        current = AnnotationStore(self.dataset).labels
        self.assertEqual(result['recovered_missing'], ['9.jpg'])
        self.assertEqual(current['9.jpg']['status'], 'draft')
        self.assertEqual(current['9.jpg']['boxes'][0]['xyxy'], [2.5, 3, 40, 50])
        self.assertEqual(geometry_hash({name: current[name] for name in self.original}), geometry_hash(self.original))

    def test_browser_conflict_never_restores_a_deleted_box(self):
        old = self.original['1.jpg']
        snapshot = dict(origin='http://127.0.0.1:51410',
                        localStorage={'drafts': json.dumps({'1.jpg': dict(old, boxes=[dict(xyxy=[1, 1, 20, 20], approved=False)])})},
                        sessionStorage={})
        path = self.dataset / 'browser.json'
        path.write_text(json.dumps(snapshot))
        result = recover_browser_snapshot(self.dataset, path)
        self.assertEqual(result['conflicts_preserved_not_overwritten'], ['1.jpg'])
        self.assertEqual((self.dataset / 'annotations/progress.json').read_bytes(), self.before)

    def test_browser_hash_mismatch_is_preserved_but_not_imported(self):
        snapshot = dict(origin='http://127.0.0.1:51410', localStorage={}, sessionStorage={},
                        working=dict(file='9.jpg', sha256='invalid', dirty=True, boxes=[]))
        path = self.dataset / 'browser.json'
        path.write_text(json.dumps(snapshot))
        result = recover_browser_snapshot(self.dataset, path)
        self.assertEqual(result['recovered_missing'], [])
        self.assertEqual(len(result['invalid']), 1)
        self.assertNotIn('9.jpg', AnnotationStore(self.dataset).labels)

    def test_confirmed_subset_provisional_split_keeps_test_empty(self):
        path = self.dataset / 'annotations/progress.json'
        labels = json.loads(path.read_text())
        for index in (0, 7):
            labels[f'{index}.jpg']['boxes'] = [dict(xyxy=[1.25, 23.5, 54.75, 67.875], approved=False)]
        path.write_text(json.dumps(labels))
        _, plan = audit(self.dataset)
        confirm_plan(self.dataset, Path(plan['backup']) / 'confirmation_plan.json', 'TEST ONLY', True)
        target = self.dataset / 'provisional.zip'
        result = package_dataset(self.dataset, target, confirmed_only=True, provisional=True)
        self.assertEqual(result['images'], 9)
        self.assertEqual(result['splits'], dict(train=7, val=2, test=0))
        self.assertFalse(result['independent_test_available'])
        with zipfile.ZipFile(target) as archive:
            self.assertIn('images/test/', archive.namelist())
            self.assertIn('labels/test/', archive.namelist())
            self.assertIn('test: null', archive.read('data.yaml').decode())
            self.assertFalse(any(name.endswith('/9.jpg') for name in archive.namelist()))
        for split in ('train', 'val'):
            self.assertGreater(result['class_balance'][split]['smoke'], 0)
            self.assertGreater(result['class_balance'][split]['no_smoke'], 0)


if __name__ == '__main__':
    unittest.main()
