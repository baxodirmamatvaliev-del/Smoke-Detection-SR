# Qo'lda tahrirlangan annotatsiyalarni zaxiralaydi; tasdiqdan keyingina metadata va YOLO eksportini yaratadi.
import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
from uuid import uuid4
import zipfile

from servers.smoke_detector import ROOT
from tools.company_annotations import AnnotationStore, validate_boxes
from tools.prepare_company_dataset import DEFAULT_DATASET, file_hash, write_json


def geometry_hash(labels):
    geometry = {name: [box['xyxy'] for box in record['boxes']] for name, record in sorted(labels.items())}
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, allow_nan=False).encode()).hexdigest()


# Annotatsiya va manifestning asl baytlari yozishdan oldin alohida nusxaga olinadi.
def backup_annotations(dataset):
    destination = dataset / 'backups' / ('audit_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    destination.mkdir(parents=True, exist_ok=False)
    files = list((dataset / 'annotations').glob('*')) + [dataset / name for name in (
        'manifest.json', 'groups.json', 'annotation_progress.json', 'provenance.json', 'selection.json')]
    records = []
    for source in files:
        if not source.is_file():
            continue
        data = source.read_bytes()
        target = destination / source.relative_to(dataset)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        if file_hash(target) != sha:
            raise ValueError('Backup integrity failure')
        records.append(dict(file=str(source.relative_to(dataset)), sha256=sha, bytes=len(data)))
    write_json(destination / 'backup_manifest.json', records)
    return destination


# Missing draft hech qachon provisional quti bilan avtomatik to'ldirilmaydi.
def audit(dataset, backup=None):
    backup = backup or backup_annotations(dataset)
    labels_path = dataset / 'annotations/progress.json'
    manifest = json.loads((dataset / 'manifest.json').read_text())
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    images = {row['file']: row for row in manifest}
    errors = []
    for filename, record in labels.items():
        try:
            image = images[filename]
            if record['sha256'] != image['sha256'] or record.get('file') != filename:
                raise ValueError('Source identity mismatch')
            validate_boxes(record['boxes'], image)
            derived = 'smoke' if record['boxes'] else 'no_smoke'
            if record.get('image_state') not in (None, '', derived):
                raise ValueError('State conflicts with boxes or is uncertain; resolve explicitly')
        except (KeyError, ValueError, TypeError, AttributeError) as error:
            errors.append(dict(file=filename, error=str(error)))
    for image in manifest:
        source = dataset / 'images' / image['file']
        if not source.is_file() or file_hash(source) != image['sha256']:
            errors.append(dict(file=image['file'], error='Missing or changed image'))
    missing = [dict(file=row['file'], provisional_boxes=len(row['provisional_boxes']),
                    leakage_group=row['leakage_group'], event_hint=row.get('event_hint'))
               for row in manifest if row['file'] not in labels]
    known = {row['file']: labels[row['file']] for row in manifest if row['file'] in labels}
    summary = dict(dataset=str(dataset), backup=str(backup), total_images=len(manifest), saved_drafts=len(known),
                   with_boxes=sum(bool(row['boxes']) for row in known.values()),
                   empty_box_lists=sum(not row['boxes'] for row in known.values()),
                   boxes=sum(len(row['boxes']) for row in known.values()), missing=len(missing),
                   missing_without_proposals=sum(not row['provisional_boxes'] for row in missing),
                   missing_with_proposals=sum(bool(row['provisional_boxes']) for row in missing),
                   missing_proposal_boxes=sum(row['provisional_boxes'] for row in missing),
                   errors=errors, statuses=dict(Counter(row.get('status') for row in known.values())),
                   image_states=dict(Counter(row.get('image_state') for row in known.values())))
    plan = dict(schema=1, dataset=str(dataset), progress_sha256=file_hash(labels_path) if labels_path.exists() else None,
                manifest_sha256=file_hash(dataset / 'manifest.json'), groups_sha256=file_hash(dataset / 'groups.json'),
                saved_files=sorted(known), missing_files=[row['file'] for row in missing],
                saved_geometry_sha256=geometry_hash(known) if not errors else None,
                errors=errors, backup=str(backup), confirmed=False)
    write_json(backup / 'audit_summary.json', summary)
    write_json(backup / 'missing_drafts.json', missing)
    write_json(backup / 'confirmation_plan.json', plan)
    lines = ['# Manual annotation audit', '',
             f'Saved: {len(known)}/{len(manifest)}. With boxes: {summary["with_boxes"]}; empty lists: {summary["empty_box_lists"]}; total saved boxes: {summary["boxes"]}.',
             f'Missing drafts: {len(missing)}. Original proposals: {summary["missing_with_proposals"]} images / {summary["missing_proposal_boxes"]} boxes; {summary["missing_without_proposals"]} originally empty.',
             f'Validation issues: {len(errors)}. Backups are byte-preserving and SHA-256 checked.', '',
             'No saved coordinate, deletion, status or approval was changed during this audit.',
             'Bulk confirmation changes approval metadata only. Empty saved lists remain empty; no saved draft is filled from model proposals.',
             'Missing records are excluded unless the human explicitly confirms their original proposals/empty lists were reviewed and left unchanged.',
             'Stop the annotation server before CLI recovery/confirmation; stale running servers must not overwrite newer files.',
             'All event groups require explicit independence confirmation before a grouped export. Unknown capture identities are not automatically certified.', '',
             '| Missing file | Original proposal count | Event hint |', '|---|---:|---|']
    lines += [f'| {row["file"]} | {row["provisional_boxes"]} | {row["event_hint"]} |' for row in missing]
    (backup / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary, plan


def assert_server_stopped(port):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=.5):
            raise ValueError(f'Stop the annotation server on port {port} before changing annotation files')
    except ConnectionRefusedError:
        pass
    except TimeoutError as error:
        raise ValueError('Could not verify that the annotation server is stopped') from error


# Browser nusxasi mavjud draft ustiga yozilmaydi; kelishmovchiliklar inson ko'rigi uchun zaxirada qoladi.
def recover_browser_snapshot(dataset, snapshot_path):
    snapshot = json.loads(snapshot_path.read_text())
    if snapshot.get('origin') not in ('http://127.0.0.1:51410', 'http://localhost:51410'):
        raise ValueError('Recovery snapshot must belong to the company annotation origin')
    store = AnnotationStore(dataset)
    backup = backup_annotations(dataset)
    (backup / 'browser_snapshot.json').write_bytes(snapshot_path.read_bytes())
    candidates = []
    for storage in ('localStorage', 'sessionStorage'):
        for value in snapshot.get(storage, {}).values():
            try:
                value = json.loads(value)
            except (ValueError, TypeError):
                continue
            if not isinstance(value, dict):
                continue
            for key in ('labels', 'drafts', 'progress', 'annotations'):
                if isinstance(value.get(key), dict):
                    value = value[key]
                    break
            if value.get('file') in store.by_name:
                candidates.append(value)
            else:
                candidates.extend(dict(record, file=name) for name, record in value.items()
                                  if name in store.by_name and isinstance(record, dict))
    working = snapshot.get('working')
    if isinstance(working, dict) and working.get('dirty') is True:
        candidates.append(working)
    updated = copy.deepcopy(store.labels)
    recovered, conflicts, invalid = [], [], []
    grouped = {}
    for candidate in candidates:
        grouped.setdefault(candidate.get('file'), []).append(candidate)
    for filename, records in grouped.items():
        try:
            image = store.by_name[filename]
            for record in records:
                if record.get('sha256') != image['sha256']:
                    raise ValueError('Browser image hash missing or mismatched')
                validate_boxes(record['boxes'], image)
            shapes = {geometry_hash({filename: record}) for record in records}
            if len(shapes) != 1:
                conflicts.append(filename)
                continue
            if filename in updated:
                if geometry_hash({filename: updated[filename]}) not in shapes:
                    conflicts.append(filename)
                continue
            record = copy.deepcopy(records[0])
            record.update(file=filename, status='draft', revision=1,
                          reviewer=record.get('reviewer') or '', image_checked=False,
                          attributes=record.get('attributes', []), image_state=record.get('image_state') or '',
                          reviewed_at=record.get('reviewed_at') or snapshot.get('captured_at'),
                          recovered_from=str(backup / 'browser_snapshot.json'))
            updated[filename] = record
            recovered.append(filename)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            invalid.append(dict(file=filename, error=str(error)))
    if recovered:
        if store.path.exists() and file_hash(store.path) != file_hash(backup / 'annotations/progress.json'):
            raise ValueError('Concurrent source change; no recovery written')
        store._atomic_json(store.path, updated)
        store.labels = updated
        store._atomic_json(dataset / 'annotation_progress.json', store.summary())
    report = dict(backup=str(backup), recovered_missing=recovered, conflicts_preserved_not_overwritten=conflicts,
                  invalid=invalid, existing_manual_drafts_unchanged=True)
    write_json(backup / 'browser_recovery_report.json', report)
    return report


# Metadata tasdig'i saved qutilarning soni, tartibi va koordinatalarini mutlaqo o'zgartirmaydi.
def confirm_plan(dataset, plan_path, reviewer, confirm_reviewed=False, include_missing=False, confirm_groups=False):
    if not confirm_reviewed or not reviewer.strip():
        raise ValueError('Explicit human review confirmation and reviewer are required')
    plan = json.loads(plan_path.read_text())
    if plan['errors'] or Path(plan['dataset']).resolve() != dataset.resolve():
        raise ValueError('Invalid or unresolved audit plan')
    path = dataset / 'annotations/progress.json'
    actual = file_hash(path) if path.exists() else None
    if actual != plan['progress_sha256'] or file_hash(dataset / 'manifest.json') != plan['manifest_sha256'] or file_hash(dataset / 'groups.json') != plan['groups_sha256']:
        raise ValueError('Source changed since audit; make a fresh backup and plan')
    store = AnnotationStore(dataset)
    updated = copy.deepcopy(store.labels)
    stamp = datetime.now(timezone.utc).isoformat()
    for filename in plan['saved_files']:
        record = updated[filename]
        record.update(status='approved', image_state='smoke' if record['boxes'] else 'no_smoke',
                      image_checked=True, reviewer=record.get('reviewer') or reviewer.strip(),
                      revision=record.get('revision', 0) + 1, bulk_confirmed_at=stamp,
                      confirmation_basis='Explicit human bulk confirmation of saved manual draft')
        for box in record['boxes']:
            box['approved'] = True
    if include_missing:
        for filename in plan['missing_files']:
            image = store.by_name[filename]
            boxes = [dict(xyxy=copy.deepcopy(box['xyxy']), approved=True) for box in image['provisional_boxes']]
            updated[filename] = dict(file=filename, sha256=image['sha256'], image_state='smoke' if boxes else 'no_smoke',
                boxes=boxes, reviewer=reviewer.strip(), image_checked=True, status='approved', attributes=[],
                revision=1, reviewed_at=stamp, bulk_confirmed_at=stamp,
                confirmation_basis='Explicit human confirmation: missing draft was reviewed and original boxes/empty list left unchanged')
    retained = {name: updated[name] for name in plan['saved_files']}
    if geometry_hash(retained) != plan['saved_geometry_sha256']:
        raise ValueError('Manual geometry changed; refusing confirmation')
    for filename, record in updated.items():
        validate_boxes(record['boxes'], store.by_name[filename])
    backup = backup_annotations(dataset)
    if (file_hash(path) if path.exists() else None) != actual:
        raise ValueError('Concurrent annotation change; no confirmation written')
    store._atomic_json(path, updated)
    store.labels = updated
    store._atomic_json(dataset / 'annotation_progress.json', store.summary())
    if confirm_groups:
        for group in store.groups:
            store.assign_group(dict(group=group, confirmed=True, reviewer=reviewer.strip()))
    result = dict(backup=str(backup), confirmed=len(updated), missing_excluded=0 if include_missing else len(plan['missing_files']),
                  saved_geometry_preserved=True, saved_geometry_sha256=geometry_hash(retained),
                  progress_sha256=file_hash(path), summary=store.summary())
    write_json(backup / 'confirmation_result.json', result)
    return result


# ZIP ichidagi har bir rasm va label tasdiqlangan snapshot bilan qayta solishtiriladi.
def package_dataset(dataset, destination, confirmed_only=False, provisional=False):
    if destination.exists():
        raise ValueError('ZIP already exists; do not overwrite it')
    store = AnnotationStore(dataset)
    if not confirmed_only and (set(store.labels) != set(store.by_name) or any(record['status'] != 'approved' for record in store.labels.values())):
        raise ValueError('Every image needs explicit approval before packaging this complete dataset')
    result = store.export(provisional=provisional)
    exported = Path(result['directory'])
    if not exported.is_absolute():
        exported = ROOT / exported
    approved = {name: record for name, record in store.labels.items() if record['status'] == 'approved'}
    statistics = dict(images=len(approved), smoke_images=sum(bool(record['boxes']) for record in approved.values()),
                      negative_images=sum(not record['boxes'] for record in approved.values()),
                      boxes=sum(len(record['boxes']) for record in approved.values()),
                      excluded_images=len(store.by_name)-len(approved), split_counts=result['split_counts'],
                      class_balance=result['class_balance'], saved_geometry_sha256=geometry_hash(approved),
                      source_annotations_sha256=file_hash(store.path), independent_test_available=not provisional)
    write_json(exported / 'dataset_statistics.json', statistics)
    temporary = destination.with_name('.pending_' + uuid4().hex + '.zip')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for source in sorted(exported.rglob('*')):
            if source.is_file() or (source.is_dir() and not any(source.iterdir())):
                archive.write(source, source.relative_to(exported).as_posix())
    manifest = json.loads((exported / 'export_manifest.json').read_text())
    approved_names = {name for name, record in store.labels.items() if record['status'] == 'approved'}
    if {item['file'] for item in manifest} != approved_names:
        raise ValueError('Export differs from the explicitly approved image set')
    seen_groups, seen_components = {}, {}
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP CRC failure')
        yaml = archive.read('data.yaml').decode()
        if '.pending_' in yaml or 'path:' in yaml:
            raise ValueError('data.yaml is not portable')
        for item in manifest:
            name, split = item['file'], item['split']
            image = store.by_name[name]
            for mapping, group in ((seen_groups, item['group']), (seen_components, image['near_duplicate_group'])):
                if group in mapping and mapping[group] != split:
                    raise ValueError('Leakage group crosses export splits')
                mapping[group] = split
            if hashlib.sha256(archive.read(f'images/{split}/{name}')).hexdigest() != image['sha256']:
                raise ValueError('Packaged image hash mismatch')
            lines = []
            for box in store.labels[name]['boxes']:
                x1, y1, x2, y2 = box['xyxy']
                values = ((x1+x2)/2/image['width'], (y1+y2)/2/image['height'],
                          (x2-x1)/image['width'], (y2-y1)/image['height'])
                lines.append('0 ' + ' '.join(f'{value:.8f}' for value in values))
            expected = '\n'.join(lines) + ('\n' if lines else '')
            if archive.read(f'labels/{split}/{Path(name).stem}.txt').decode() != expected:
                raise ValueError('Packaged labels differ from manual boxes')
        if provisional and (result['split_counts']['test'] or 'test: null' not in yaml):
            raise ValueError('Unverified independent test must remain empty')
    temporary.rename(destination)
    return dict(zip=str(destination), sha256=file_hash(destination), images=len(manifest),
                splits=result['split_counts'], class_balance=result['class_balance'], export=str(exported), verified=True,
                independent_test_available=not provisional, statistics=statistics)


def main():
    parser = argparse.ArgumentParser(description='Back up manual drafts; confirm/export only after explicit human approval')
    parser.add_argument('stage', choices=('audit', 'recover', 'confirm', 'package'))
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--reviewer', default='')
    parser.add_argument('--confirm-reviewed', action='store_true')
    parser.add_argument('--confirm-missing-unchanged', action='store_true')
    parser.add_argument('--confirm-groups-independent', action='store_true')
    parser.add_argument('--server-port', type=int, default=51410)
    parser.add_argument('--zip', type=Path, default=ROOT / 'dataset/company_smoke_v1_YOLO.zip')
    parser.add_argument('--confirmed-only', action='store_true')
    parser.add_argument('--provisional-train-val', action='store_true')
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    if args.stage == 'audit':
        result, _ = audit(dataset)
    else:
        assert_server_stopped(args.server_port)
        if args.stage == 'recover':
            if args.snapshot is None:
                parser.error('--snapshot is required')
            result = recover_browser_snapshot(dataset, args.snapshot)
        elif args.stage == 'confirm':
            if args.plan is None:
                parser.error('--plan is required')
            result = confirm_plan(dataset, args.plan, args.reviewer, args.confirm_reviewed,
                                  args.confirm_missing_unchanged, args.confirm_groups_independent)
        else:
            result = package_dataset(dataset, args.zip.resolve(), args.confirmed_only, args.provisional_train_val)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
