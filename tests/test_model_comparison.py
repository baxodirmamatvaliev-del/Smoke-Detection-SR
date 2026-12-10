# Namuna tanlashdagi takrorlarni va checkpoint tekshiruvining deserializatsiyasiz ishlashini tekshiradi.
import unittest
from unittest.mock import patch

from tools.compare_smoke_models import audit_checkpoints, near_duplicate, select_images


def candidate(index, archive='C.zip'):
    return dict(sha256=f'{index:064x}', pixel_sha256=f'pixels-{index}',
                sources=[dict(archive=archive, member=f'{index}.jpg')],
                width=1920, height=1080, brightness=index * 30,
                dhash=index, preview=[index * 30] * 144)


class SampleTests(unittest.TestCase):
    def test_pixel_duplicates_are_rejected(self):
        left = candidate(1)
        right = candidate(2)
        right['pixel_sha256'] = left['pixel_sha256']
        self.assertTrue(near_duplicate(left, right))

    def test_similar_frames_are_rejected(self):
        left = candidate(1)
        right = candidate(2)
        right['preview'] = [value + 2 for value in left['preview']]
        self.assertTrue(near_duplicate(left, right))
        self.assertFalse(near_duplicate(left, candidate(5)))

    def test_selection_is_deterministic_and_spans_archives(self):
        inventory = [candidate(i, 'C.zip' if i % 2 else 'C1.zip') for i in range(8)]
        first, _ = select_images(inventory, count=6)
        second, _ = select_images(list(reversed(inventory)), count=6)
        self.assertEqual(first, second)
        self.assertEqual(len({item['sha256'] for item in first}), 6)
        self.assertEqual({item['sources'][0]['archive'] for item in first}, {'C.zip', 'C1.zip'})

    def test_insufficient_distinct_images_fail(self):
        with self.assertRaises(ValueError):
            select_images([candidate(1)], count=2)

    def test_audit_never_unpickles(self):
        from tools.compare_smoke_models import MODELS
        if not all(path.exists() for path, _ in MODELS.values()):
            self.skipTest('Local checkpoints unavailable')
        with patch('pickle.loads', side_effect=AssertionError('Unsafe loading')):
            audit = audit_checkpoints()
        self.assertTrue(audit['A']['trusted'])
        self.assertTrue(audit['C']['trusted'])
        self.assertFalse(audit['B']['trusted'])
        self.assertEqual(audit['A']['class_mapping_static'], {0: 'smoke'})
        self.assertEqual(audit['B']['class_mapping_static'], {0: 'smoke', 1: 'fire'})
        self.assertEqual(audit['C']['class_mapping_static'], {0: 'smoke', 1: 'fire'})
        self.assertTrue(all(not item['byte_identical_to'] for item in audit.values()))


if __name__ == '__main__':
    unittest.main()
