# Aniq eskirgan artefaktlarni avval SHA-256 zaxiraga oladi; noma'lum fayllarni o'chirmaydi.
import argparse
from datetime import datetime, timezone
import hashlib
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GENERATED = (
    'output/model_c_integration/annotations_640',
    'output/model_c_integration/annotations_1280',
    'output/model_comparison/side_by_side',
    'output/smoke_false_positive_review/threshold_0.20',
    'output/smoke_false_positive_review/threshold_0.30',
    'output/smoke_false_positive_review/threshold_0.40',
    'output/smoke_false_positive_review/threshold_0.50',
    'output/smoke_false_positive_review/threshold_panels',
    'dataset/company_smoke_v1/exports/0aeb086a6b1d45eca417afc2c03d1453',
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def verify_blob(backup, sha):
    raw = backup / 'blobs' / sha
    if raw.exists():
        actual = digest(raw)
    else:
        with lzma.open(raw.with_suffix('.xz'), 'rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != sha:
        raise ValueError('Recovery blob hash mismatch')


def project_files():
    for directory, names, files in os.walk(ROOT):
        names[:] = [name for name in names if name != '.git' and not (Path(directory) / name).is_symlink()]
        for name in files:
            path = Path(directory) / name
            if path.is_file() and not path.is_symlink():
                yield path


def candidates():
    selected = set()
    for folder in GENERATED:
        path = ROOT / folder
        if path.exists():
            selected.update(file for file in path.rglob('*') if file.is_file() and not file.is_symlink()
                            and (folder.startswith('dataset/') or file.suffix in ('.png', '.jpg')))
    validation = ROOT / 'output/tcp_model_c_validation.json'
    active = set()
    if validation.exists():
        active = {ROOT / row['annotated_image'] for row in json.loads(validation.read_text()).get('responses', []) if row.get('annotated_image')}
    for path in project_files():
        relative = path.relative_to(ROOT)
        if 'backups' in relative.parts:
            continue
        if ('__pycache__' in relative.parts and relative.parts[0] in ('servers', 'tools', 'tests')) or relative.parts[0] == '.playwright-cli' or relative == Path('.DS_Store'):
            selected.add(path)
        elif relative.parts[:2] == ('output', 'integration_test_annotations') and path not in active:
            selected.add(path)
        elif relative.parts[0] == 'output' and path.parent == ROOT / 'output' and path.name.startswith('company_annotation_') and path.suffix == '.png':
            selected.add(path)
        elif relative.parts[:2] == ('output', 'smoke_false_positive_review') and path.name.startswith(('inspection_', 'ui_')) and path.suffix in ('.jpg', '.png'):
            selected.add(path)
    return sorted(selected)


def protected_files(files, deleted):
    protected = []
    for path in files:
        relative = path.relative_to(ROOT)
        if path in deleted:
            continue
        if relative.parts[0] in ('client', 'dataset', 'models', 'samples'):
            protected.append(path)
        elif relative.parts[0] == 'output' and any(word in path.name for word in ('human', 'ground_truth', 'progress', 'recovery')):
            protected.append(path)
    protected += [ROOT.parent / 'company_smoke_v1_YOLO.zip', ROOT.parent / 'Smoke/industrial_fire_smoke.pt']
    return sorted(set(path for path in protected if path.is_file()))


# APFS clone mustaqil nusxa bo'lib qoladi; o'chirishdan oldin har blob qayta tekshiriladi.
def make_backup():
    free_before = shutil.disk_usage(ROOT).free
    files = list(project_files())
    removed = candidates()
    if any('backups' in path.relative_to(ROOT).parts for path in removed):
        raise ValueError('Existing recovery backups must not be cleanup candidates')
    destination = ROOT / 'dataset/company_smoke_v1/backups' / ('cleanup_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    blobs = destination / 'blobs'
    blobs.mkdir(parents=True, exist_ok=False)
    records = []
    source_folders = ('servers', 'tools', 'tests', 'docs', 'config')
    snapshots = [path for path in files if path.relative_to(ROOT).parts[0] in source_folders]
    snapshots += [path for path in files if path.parent == ROOT and path.name in ('AGENTS.md', '.gitignore', 'requirements-inference.txt', 'README.md')]
    snapshots += list((ROOT / 'dataset/company_smoke_v1/annotations').glob('*'))
    for path in sorted(set(removed + snapshots)):
        if not path.is_file():
            continue
        sha = digest(path)
        blob = blobs / sha
        if not blob.exists():
            subprocess.run(['/bin/cp', '-c', str(path), str(blob)], check=True, capture_output=True)
            if digest(blob) != sha:
                raise ValueError('Backup blob hash mismatch')
        records.append(dict(path=str(path.relative_to(ROOT)), sha256=sha, bytes=path.stat().st_size,
                            mode=path.stat().st_mode & 0o777, delete=path in removed))
    protected = [dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size)
                 for path in protected_files(files, set(removed))]
    manifest = dict(root=str(ROOT), free_before=free_before, files=records, protected=protected,
                    source_delete_bytes=sum(record['bytes'] for record in records if record['delete']),
                    blobs=len(list(blobs.iterdir())), blob_logical_bytes=sum(path.stat().st_size for path in blobs.iterdir()))
    write_json(destination / 'manifest.json', manifest)
    print(json.dumps(dict(backup=str(destination), delete_files=len(removed),
                         source_delete_bytes=manifest['source_delete_bytes'], unique_backup_bytes=manifest['blob_logical_bytes']), indent=2), flush=True)
    return destination


def verify_protected(manifest):
    for record in manifest['protected']:
        path = Path(record['path'])
        if not path.is_file() or digest(path) != record['sha256']:
            raise ValueError(f'Protected file changed: {path}')


def apply_backup(backup):
    manifest = json.loads((backup / 'manifest.json').read_text())
    if manifest['root'] != str(ROOT):
        raise ValueError('Backup belongs to another project')
    removed = [record for record in manifest['files'] if record['delete']]
    allowed = set(candidates())
    verify_protected(manifest)
    for record in removed:
        path = ROOT / record['path']
        if path not in allowed or path.is_symlink() or digest(path) != record['sha256']:
            raise ValueError(f'Candidate changed since backup: {record["path"]}')
        verify_blob(backup, record['sha256'])
    for record in removed:
        (ROOT / record['path']).unlink()
    # Faqat o'chirilgan fayllarning bo'sh kataloglari olib tashlanadi.
    directories = {parent for record in removed for parent in (ROOT / record['path']).parents if parent != ROOT and ROOT in parent.parents}
    for path in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    for folder in GENERATED:
        root = ROOT / folder
        if root.is_dir():
            for path in sorted(root.rglob('*'), key=lambda path: len(path.parts), reverse=True):
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
            if not any(root.iterdir()):
                root.rmdir()
    verify_protected(manifest)
    result = dict(backup=str(backup), deleted_files=len(removed), archived_logical_bytes=manifest['source_delete_bytes'],
                  disk_free_before=manifest['free_before'], disk_free_after=shutil.disk_usage(ROOT).free,
                  protected_files_verified=len(manifest['protected']))
    result['net_disk_space_recovered'] = result['disk_free_after'] - result['disk_free_before']
    write_json(backup / 'cleanup_result.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


# Bir xil hash mavjud bo'lsa tegilmaydi; boshqa o'zgarish ustiga yozish uchun aniq --overwrite kerak.
def restore(backup, overwrite=False, include_source=False):
    manifest = json.loads((backup / 'manifest.json').read_text())
    count = 0
    for record in manifest['files']:
        if not record['delete'] and not include_source:
            continue
        path = ROOT / record['path']
        if not path.resolve().is_relative_to(ROOT) or '.git' in path.relative_to(ROOT).parts:
            raise ValueError('Invalid recovery path')
        if path.exists():
            if digest(path) == record['sha256']:
                continue
            if not overwrite:
                raise ValueError(f'Changed file exists; recovery stopped: {path}')
        blob = backup / 'blobs' / record['sha256']
        verify_blob(backup, record['sha256'])
        path.parent.mkdir(parents=True, exist_ok=True)
        if blob.exists():
            subprocess.run(['/bin/cp', '-c', str(blob), str(path)], check=True, capture_output=True)
        else:
            with lzma.open(blob.with_suffix('.xz'), 'rb') as source, path.open('wb') as destination:
                shutil.copyfileobj(source, destination)
        path.chmod(record['mode'])
        if digest(path) != record['sha256']:
            raise ValueError('Restored file hash mismatch')
        count += 1
    print('Restored files:', count)


def main():
    global ROOT
    parser = argparse.ArgumentParser(description='Conservative project cleanup with hash-verified recovery')
    parser.add_argument('stage', choices=('backup', 'apply', 'verify', 'restore'))
    parser.add_argument('--backup', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--include-source', action='store_true')
    parser.add_argument('--root', type=Path)
    args = parser.parse_args()
    if args.root is not None:
        ROOT = args.root.resolve()
    if args.stage == 'backup':
        make_backup()
        return
    if args.backup is None:
        parser.error('--backup is required')
    backup = args.backup.resolve()
    if args.stage == 'apply':
        apply_backup(backup)
    elif args.stage == 'verify':
        verify_protected(json.loads((backup / 'manifest.json').read_text()))
        print('Protected hashes verified')
    else:
        restore(backup, args.overwrite, args.include_source)


if __name__ == '__main__':
    main()
