"""Read-only archive audit; never extracts data or loads pickle objects."""
import argparse
import bz2
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import tarfile
import time
import zipfile

import numpy as np


def safe_name(name):
    p = PurePosixPath(name)
    return (not p.is_absolute() and bool(p.parts) and p.parts[0] == 'CMU'
            and all(x not in ('..', '.') and ':' not in x and '\\' not in x
                    and not x.endswith((' ', '.')) for x in p.parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/indexes/cmu'))
    parser.add_argument('--workers', type=int, default=1,
                        help='Optional indexed_bzip2 parallel decoder; default uses stdlib bz2')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows, errors, seen = [], [], set()
    summary = {'archive': str(args.archive.resolve()), 'archive_bytes': args.archive.stat().st_size,
               'status': 'running', 'members': 0, 'directories': 0, 'regular_files': 0,
               'payload_bytes': 0, 'errors': errors}
    report = args.output / 'audit.json'
    report.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    try:
        if args.workers > 1:
            import indexed_bzip2
            stream_context = indexed_bzip2.open(str(args.archive), parallelization=args.workers)
            summary['decoder'] = 'indexed_bzip2'
        else:
            stream_context = bz2.open(args.archive, 'rb')
            summary['decoder'] = 'stdlib.bz2'
        with stream_context as stream:
            with tarfile.open(fileobj=stream, mode='r|', bufsize=1024*1024) as archive:
                for member in archive:
                    summary['members'] += 1
                    key = member.name.casefold().rstrip('/')
                    if not safe_name(member.name) or key in seen or not (member.isfile() or member.isdir()):
                        errors.append({'path': member.name, 'error': 'unsafe/duplicate path or unsupported member type'})
                    seen.add(key)
                    if member.isdir():
                        summary['directories'] += 1
                        continue
                    if not member.isfile():
                        continue
                    summary['regular_files'] += 1
                    summary['payload_bytes'] += member.size
                    row = {'path': member.name, 'bytes': member.size,
                           'kind': 'motion' if member.name.endswith('_stageii.npz') else 'metadata',
                           'subject': PurePosixPath(member.name).parent.name,
                           'clip_id': PurePosixPath(member.name).stem.removesuffix('_stageii'),
                           'frames': '', 'fps': '', 'duration_s': '', 'model_type': '',
                           'gender': '', 'arrays': {}, 'object_arrays': [], 'error': ''}
                    try:
                        payload = archive.extractfile(member).read()
                        if len(payload) != member.size:
                            raise ValueError('truncated member')
                        row['sha256'] = hashlib.sha256(payload).hexdigest()
                        if member.name.endswith('.npz'):
                            with zipfile.ZipFile(io.BytesIO(payload)) as z:
                                if len(set(z.namelist())) != len(z.namelist()):
                                    raise ValueError('duplicate ZIP entries')
                                for info in z.infolist():
                                    # Reading every ZIP entry validates its CRC, including object arrays.
                                    raw = z.read(info)
                                    if not info.filename.endswith('.npy'):
                                        continue
                                    field = info.filename[:-4]
                                    f = io.BytesIO(raw)
                                    version = np.lib.format.read_magic(f)
                                    if version == (1, 0):
                                        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                                    elif version == (2, 0):
                                        shape, _, dtype = np.lib.format.read_array_header_2_0(f)
                                    else:
                                        raise ValueError(f'unsupported NPY header version: {version}')
                                    row['arrays'][field] = {'shape': shape, 'dtype': str(dtype)}
                                    if dtype.hasobject:
                                        row['object_arrays'].append(field)
                                        continue
                                    a = np.load(io.BytesIO(raw), allow_pickle=False)
                                    if a.dtype.kind in 'fc' and not np.isfinite(a).all():
                                        raise ValueError(f'non-finite array: {field}')
                                    if field in ('mocap_frame_rate', 'mocap_framerate'):
                                        row['fps'] = float(a.item())
                                    if field in ('surface_model_type', 'gender') and a.size == 1:
                                        row['model_type' if field == 'surface_model_type' else field] = str(a.item())
                                if row['kind'] == 'motion':
                                    arrays = row['arrays']
                                    if 'poses' not in arrays or 'trans' not in arrays:
                                        raise ValueError('missing poses/trans')
                                    n = arrays['poses']['shape'][0]
                                    if n <= 0 or arrays['trans']['shape'] != (n, 3):
                                        raise ValueError('invalid poses/trans frame shape')
                                    if not row['fps'] or not math.isfinite(row['fps']) or row['fps'] <= 0:
                                        raise ValueError('invalid/missing FPS')
                                    row['frames'] = n
                                    row['duration_s'] = n / row['fps']
                    except Exception as exc:
                        row['error'] = str(exc)
                        errors.append({'path': member.name, 'error': str(exc)})
                    rows.append(row)
                    if len(rows) % 100 == 0:
                        print(f"{len(rows)} files; {summary['payload_bytes']/2**30:.2f} GiB; {time.monotonic()-started:.0f}s", flush=True)
            # tar iteration stops at its end marker; drain bzip2 to validate its trailer.
            trailing = 0
            while chunk := stream.read(8*1024*1024):
                trailing += len(chunk)
                if chunk.strip(b'\0'):
                    raise ValueError('nonzero data after tar end marker')
            summary['trailing_zero_bytes'] = trailing
        summary['bzip2_stream_valid'] = True
    except Exception as exc:
        errors.append({'path': str(args.archive), 'error': repr(exc)})
        summary['bzip2_stream_valid'] = False
    print('Computing archive SHA-256...', flush=True)
    with args.archive.open('rb') as f:
        summary['archive_sha256'] = hashlib.file_digest(f, 'sha256').hexdigest()
    motions = [r for r in rows if r['kind'] == 'motion']
    summary.update(status='passed' if not errors else 'failed', motion_files=len(motions),
                   metadata_files=len(rows)-len(motions), subjects=len({r['subject'] for r in motions}),
                   stagei_files=sum(r['path'].endswith('_stagei.npz') for r in rows),
                   license_files=sum(PurePosixPath(r['path']).name == 'LICENSE.txt' for r in rows),
                   total_frames=sum(r['frames'] for r in motions if r['frames'] != ''),
                   total_duration_s=sum(r['duration_s'] for r in motions if r['duration_s'] != ''),
                   elapsed_s=round(time.monotonic()-started, 1),
                   object_array_files=sum(bool(r['object_arrays']) for r in rows))
    with (args.output/'manifest.jsonl').open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
    fields = ['path','kind','subject','clip_id','bytes','frames','fps','duration_s','model_type','gender','sha256','error']
    with (args.output/'motions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(motions)
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
