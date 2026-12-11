"""Install the three original PKL weights from a user-downloaded SMPL-X v1.1 ZIP."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import uuid
import zipfile

PROJECT = Path(__file__).resolve().parents[1]


def digest_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--destination', type=Path, default=PROJECT/'assets/body_models/smplx')
    p.add_argument('--report', type=Path, default=PROJECT/'evaluation/reports/smplx_installation.json')
    a = p.parse_args()
    archive, destination = a.archive.resolve(), a.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    names = [f'SMPLX_{gender}.pkl' for gender in ('MALE', 'FEMALE', 'NEUTRAL')]
    report = {'status': 'running', 'installed_at_utc': datetime.now(timezone.utc).isoformat(),
              'source': 'user_provided_download', 'archive': str(archive),
              'archive_bytes': archive.stat().st_size,
              'archive_sha256': digest_file(archive), 'files': []}
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError('ZIP contains duplicate paths')
        entries = {name: z.getinfo('models/smplx/'+name) for name in names}
        required = sum(info.file_size for info in entries.values())
        if shutil.disk_usage(destination).free < required+256*1024**2:
            raise ValueError('Insufficient free space for original PKL files')
        for name, info in entries.items():
            target = destination/name
            hasher = hashlib.sha256()
            if target.exists():
                # Validate the archive entry CRC and compare content without replacing an existing file.
                with z.open(info) as source:
                    while chunk := source.read(1024*1024):
                        hasher.update(chunk)
                if target.stat().st_size != info.file_size or digest_file(target) != hasher.hexdigest():
                    raise ValueError(f'Existing model differs; refusing overwrite: {target}')
            else:
                temporary = target.with_name(name+'.'+uuid.uuid4().hex[:12]+'.tmp')
                with z.open(info) as source, temporary.open('xb') as output:
                    while chunk := source.read(1024*1024):
                        hasher.update(chunk)
                        output.write(chunk)
                if temporary.stat().st_size != info.file_size or digest_file(temporary) != hasher.hexdigest():
                    raise ValueError(f'Written file failed verification: {temporary}')
                temporary.rename(target)
            report['files'].append({'path': str(target), 'archive_member': info.filename,
                                    'bytes': info.file_size, 'sha256': hasher.hexdigest(),
                                    'zip_crc_verified': True, 'written_sha256_verified': True})
            print(f'{name}: {info.file_size:,} bytes verified', flush=True)
        if 'models/smplx/version.txt' in z.namelist():
            report['upstream_version'] = z.read('models/smplx/version.txt').decode('utf-8').strip()
    report['status'] = 'installed_verified'
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Installed original PKL models: {destination}', flush=True)


if __name__ == '__main__':
    main()
