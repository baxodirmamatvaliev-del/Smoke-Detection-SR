# Cleanup faqat tasdiqlangan artefaktlarni olib, inson annotatsiyasi va zaxiradan tiklashni saqlashini tekshiradi.
from contextlib import redirect_stdout
import io
import json
import lzma
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import project_cleanup as cleanup


@unittest.skipUnless(sys.platform == 'darwin', 'APFS clone backup is a macOS cleanup tool')
class CleanupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='safe-cleanup-test-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        root_patch = patch.object(cleanup, 'ROOT', self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.preview = self.root / 'output/model_c_integration/annotations_640/a.png'
        self.preview.parent.mkdir(parents=True)
        self.preview.write_bytes(b'GENERATED PREVIEW FIXTURE')
        self.duplicate = self.preview.with_name('b.png')
        self.duplicate.write_bytes(self.preview.read_bytes())
        self.annotation = self.root / 'dataset/company_smoke_v1/annotations/progress.json'
        self.annotation.parent.mkdir(parents=True)
        self.annotation.write_text('{"manual": {"boxes": []}}')
        self.prior_backup = self.root / 'dataset/company_smoke_v1/backups/prior/manual.json'
        self.prior_backup.parent.mkdir(parents=True)
        self.prior_backup.write_text('{"preserve": true}')
        self.code = self.root / 'tools/live.py'
        self.code.parent.mkdir()
        self.code.write_text('# Original fixture source\n')
        self.output = io.StringIO()

    def backup(self):
        with redirect_stdout(self.output):
            return cleanup.make_backup()

    def apply(self, backup):
        with redirect_stdout(self.output):
            return cleanup.apply_backup(backup)

    def test_backup_precedes_deletion_and_deduplicates_blobs(self):
        backup = self.backup()
        self.assertTrue(self.preview.exists())
        records = json.loads((backup / 'manifest.json').read_text())['files']
        previews = [record for record in records if record['path'].endswith('.png')]
        self.assertEqual(len(previews), 2)
        self.assertEqual(previews[0]['sha256'], previews[1]['sha256'])
        self.assertTrue((backup / 'blobs' / previews[0]['sha256']).exists())

    def test_cleanup_preserves_manual_records_and_prior_backups(self):
        original = self.annotation.read_bytes()
        backup = self.backup()
        self.apply(backup)
        self.assertFalse(self.preview.exists())
        self.assertEqual(self.annotation.read_bytes(), original)
        self.assertTrue(self.prior_backup.exists())
        self.assertTrue(self.code.exists())

    def test_changed_candidate_prevents_deletion(self):
        backup = self.backup()
        self.preview.write_bytes(b'NEW CONTENT')
        with self.assertRaisesRegex(ValueError, 'Candidate changed'):
            self.apply(backup)
        self.assertTrue(self.duplicate.exists())

    def test_compressed_recovery_does_not_overwrite_changed_source(self):
        backup = self.backup()
        records = json.loads((backup / 'manifest.json').read_text())['files']
        preview = next(record for record in records if record['path'].endswith('a.png'))
        self.apply(backup)
        blob = backup / 'blobs' / preview['sha256']
        blob.with_suffix('.xz').write_bytes(lzma.compress(blob.read_bytes()))
        blob.unlink()
        self.code.write_text('# Keep newer source\n')
        with redirect_stdout(self.output):
            cleanup.restore(backup)
        self.assertEqual(self.preview.read_bytes(), b'GENERATED PREVIEW FIXTURE')
        self.assertEqual(self.code.read_text(), '# Keep newer source\n')
        cleanup.verify_blob(backup, preview['sha256'])

    def test_unknown_or_human_files_inside_preview_folders_are_preserved(self):
        human = self.preview.parent / 'human_labels.json'
        human.write_text('{"keep": true}')
        self.assertNotIn(human, cleanup.candidates())


if __name__ == '__main__':
    unittest.main()
