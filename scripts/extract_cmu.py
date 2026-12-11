"""Extract an audited CMU archive into a NEW destination, then verify every hash.

Default is a dry run. A failed staging directory is kept for inspection.
"""
import argparse
import bz2
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import uuid
import sys
import time
from datetime import datetime, timezone

from audit_cmu import safe_name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--index', type=Path, default=Path('data/indexes/cmu'))
    p.add_argument('--destination', type=Path, required=True,
                   help='New dataset root; extracted files will be under ROOT/CMU')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--workers', type=int, default=1,
                   help='Use optional indexed_bzip2 for parallel decoding')
    p.add_argument('--receipt', type=Path, help='Write a project-local extraction receipt after success')
    a = p.parse_args()
    audit = json.loads((a.index/'audit.json').read_text(encoding='utf-8'))
    if audit['status'] != 'passed':
        raise ValueError('Audit must pass before extraction')
    rows = [json.loads(line) for line in (a.index/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    expected = {r['path']: r for r in rows}
    if len(expected) != len(rows) or any(not safe_name(n) for n in expected):
        raise ValueError('Invalid manifest')
    dest = a.destination.resolve()
    if dest.exists() or not dest.parent.is_dir():
        raise ValueError('Destination must not exist; its parent must exist')
    # Reject junctions/symlinks in the storage parent chain.
    for parent in (dest.parent, *dest.parent.parents):
        if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
            raise ValueError(f'Storage parent is a link/junction: {parent}')
    required = audit['payload_bytes'] + max(2*1024**3, audit['payload_bytes']//10)
    free = shutil.disk_usage(dest.parent).free
    print(json.dumps({'destination': str(dest), 'payload_bytes': audit['payload_bytes'],
                      'required_free_bytes': required, 'free_bytes': free,
                      'execute': a.execute}, indent=2))
    if free < required:
        raise ValueError('Insufficient free disk space')
    if not a.execute:
        return
    if a.workers < 1:
        raise ValueError('workers must be positive')
    started = time.monotonic()
    if a.workers > 1:
        # Optional decoder may be installed locally without changing system Python.
        local_decoder = Path(__file__).resolve().parents[1]/'data/indexes/cmu/tools/runtime'
        if local_decoder.is_dir():
            sys.path.insert(0, str(local_decoder))
        import indexed_bzip2
    print('Checking archive SHA-256...', flush=True)
    with a.archive.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != audit['archive_sha256']:
        raise ValueError('Archive hash does not match audit')
    stage = dest.with_name(dest.name+'.staging-'+uuid.uuid4().hex[:12])
    stage.mkdir(exist_ok=False)
    seen = set()
    print(f'Extracting into staging directory: {stage}', flush=True)
    stream_context = (indexed_bzip2.open(str(a.archive), parallelization=a.workers)
                      if a.workers > 1 else bz2.open(a.archive, 'rb'))
    with stream_context as stream:
        with tarfile.open(fileobj=stream, mode='r|', bufsize=1024*1024) as t:
            for member in t:
                if not safe_name(member.name) or not (member.isdir() or member.isfile()):
                    raise ValueError(f'Unsafe member: {member.name}')
                target = stage.joinpath(*member.name.split('/'))
                if not target.resolve().is_relative_to(stage.resolve()):
                    raise ValueError('Path escapes staging directory')
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                row = expected.get(member.name)
                if row is None or member.name in seen or member.size != row['bytes']:
                    raise ValueError(f'Manifest mismatch: {member.name}')
                target.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(member) as source, target.open('xb') as output:
                    shutil.copyfileobj(source, output, 1024*1024)
                # Re-read the written file to verify storage contents, not just the stream.
                with target.open('rb') as f:
                    actual = hashlib.file_digest(f, 'sha256').hexdigest()
                if target.stat().st_size != row['bytes'] or actual != row['sha256']:
                    raise ValueError(f'File verification failed: {member.name}')
                seen.add(member.name)
                if len(seen) % 100 == 0:
                    print(f'{len(seen)}/{len(expected)} verified', flush=True)
        while chunk := stream.read(8*1024*1024):
            if chunk.strip(b'\0'):
                raise ValueError('Unexpected data after tar end')
    if seen != set(expected):
        raise ValueError('Missing files')
    receipt = {
        'status': 'verified', 'dataset_root': str(dest),
        'archive_sha256': digest, 'files_verified': len(seen),
        'motion_files': audit['motion_files'], 'payload_bytes': audit['payload_bytes'],
        'manifest_sha256': hashlib.sha256((a.index/'manifest.jsonl').read_bytes()).hexdigest(),
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_s': round(time.monotonic()-started, 1)
    }
    (stage/'EXTRACTION_VERIFIED.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    stage.rename(dest)
    if a.receipt:
        a.receipt.parent.mkdir(parents=True, exist_ok=True)
        a.receipt.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(f'Verified dataset ready: {dest / "CMU"}')


if __name__ == '__main__':
    main()
