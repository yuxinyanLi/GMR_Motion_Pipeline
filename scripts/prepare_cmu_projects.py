"""Create ten project folders containing verified copies of complete candidate NPZs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import uuid


def copy_verified(source, target, expected_sha256):
    """Keep matching existing copies; refuse to overwrite different content."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with target.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        if actual != expected_sha256:
            raise ValueError(f'Existing local copy differs; refusing overwrite: {target}')
        return
    temporary = target.with_name(target.name+'.'+uuid.uuid4().hex[:12]+'.tmp')
    shutil.copyfile(source, temporary)
    with temporary.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if temporary.stat().st_size != source.stat().st_size or actual != expected_sha256:
        raise ValueError(f'Local copy failed verification: {temporary}')
    temporary.rename(target)


def prepare(root, output, index, categories):
    root, output = root.resolve(), output.resolve()
    marker = json.loads((root/'EXTRACTION_VERIFIED.json').read_text(encoding='utf-8'))
    expected_manifest = hashlib.sha256((index/'manifest.jsonl').read_bytes()).hexdigest()
    if marker['status'] != 'verified' or marker['manifest_sha256'] != expected_manifest:
        raise ValueError('Extraction receipt does not match current manifest')
    config = json.loads(categories.read_text(encoding='utf-8'))
    with (index/'catalog.csv').open(encoding='utf-8-sig', newline='') as f:
        catalog = list(csv.DictReader(f))
    summary = []
    assigned = set()
    copied_bytes = 0
    output.mkdir(parents=True, exist_ok=True)
    required = sum((root/row['relative_path']).stat().st_size
                   for row in catalog for category in config['definitions']
                   if category in row['candidate_categories'].split(';'))
    if shutil.disk_usage(output).free < required + 256*1024**2:
        raise ValueError('Insufficient disk space for full candidate copies')
    for category, definition in config['definitions'].items():
        directory = output/f"{definition['id']}_{category}"
        directory.mkdir(parents=True, exist_ok=True)
        records = []
        for row in catalog:
            if category not in row['candidate_categories'].split(';'):
                continue
            path = root.joinpath(*row['relative_path'].split('/')).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f'Missing/unsafe source file: {path}')
            local = directory/'motions'/path.name
            copy_verified(path, local, row['sha256'])
            copied_bytes += local.stat().st_size
            priority = row['motion_id'][4:] in definition['priority_clips']
            records.append({
                'target_id': definition['id'], 'target_category': category,
                'evidence_status': definition['evidence_status'],
                'caveat': definition['caveat'], 'priority': priority,
                'source_path': str(path),
                'local_path': local.relative_to(directory).as_posix(),
                'copy_status': 'sha256_verified', **row})
            assigned.add(row['motion_id'])
        records.sort(key=lambda row: (not row['priority'], row['motion_id']))
        if not records:
            raise ValueError(f'No retrieval candidates: {category}')
        with (directory/'candidates.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        readme = (
            f"# {definition['id']} {definition['name_zh']} / {definition['name_en']}\n\n"
            f"本目录只准备候选数据，尚未运行 GMR。\n\n"
            f"- 描述检索候选：{len(records)} 条；优先候选：{sum(r['priority'] for r in records)} 条。\n"
            f"- 证据状态：`{definition['evidence_status']}`，全部 `review_status=unreviewed`。\n"
            f"- 判断限制：{definition['caveat']}\n\n"
            "`motions/` 存放本类别候选的完整原始 NPZ 副本，包含全部帧与数组，可直接打开使用。"
            "`candidates.csv` 中 `local_path` 指向本目录内完整文件，`source_path` 保留 D 盘来源。"
            "同一动作可属于多个候选类别。`priority=True` 表示优先预览，不表示已经合格。\n\n"
            "本地副本已逐文件核对 SHA-256，与原始文件一致；类别与动作质量尚未人工确认。"
            "原始帧率对照不同的文件仍需核实；数据未重采样、未切分、未修改。\n\n"
            "后续人工选片记录请另建 `review.csv`，建议字段为 motion_id、source_sha256、"
            "start_frame、end_frame、verified_fps、accepted、review_note。不要直接修改自动生成的 candidates.csv。\n"
        )
        (directory/'README.md').write_text(readme, encoding='utf-8')
        license_path = root/'CMU/LICENSE.txt'
        if license_path.is_file():
            with license_path.open('rb') as f:
                license_sha256 = hashlib.file_digest(f, 'sha256').hexdigest()
            copy_verified(license_path, directory/'LICENSE.txt', license_sha256)
        summary.append({'id': definition['id'], 'category': category,
                        'name_zh': definition['name_zh'], 'candidate_count': len(records),
                        'priority_count': sum(r['priority'] for r in records),
                        'path': str(directory.relative_to(output)),
                        'evidence_status': definition['evidence_status'],
                        'full_motion_files': len(records)})
        print(f"{definition['id']} {category}: {len(records)} complete NPZ copies verified", flush=True)
    unassigned = [row for row in catalog if row['motion_id'] not in assigned]
    with (index/'unassigned_motions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(catalog[0]))
        writer.writeheader()
        writer.writerows(unassigned)
    result = {'status': 'data_prepared_pending_preview', 'gmr_started': False,
              'dataset_root': str(root), 'motion_files': len(catalog),
              'assigned_unique_motions': len(assigned), 'unassigned_motions': len(unassigned),
              'candidate_assignments': sum(c['candidate_count'] for c in summary),
              'storage_mode': 'full_npz_copies',
              'local_motion_files': sum(c['full_motion_files'] for c in summary),
              'local_motion_bytes': copied_bytes,
              'categories': summary, 'archive_sha256': marker['archive_sha256'],
              'manifest_sha256': expected_manifest,
              'categories_sha256': hashlib.sha256(categories.read_bytes()).hexdigest()}
    (index/'preparation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# CMU 十类候选数据目录', '',
             '本阶段仅完成原始数据解压、完整性核验及按描述分配候选；尚未运行 GMR。', '',
             '每个类别的 `motions/` 内存放完整 NPZ 文件副本，全部帧与数组保持原样；`candidates.csv` 是辅助索引。', '',
             '| 编号 | 类别 | 候选数 | 优先数 |', '| --- | --- | ---: | ---: |']
    for c in summary:
        lines.append(f"| {c['id']} | [{c['name_zh']}]({c['path']}/README.md) | {c['candidate_count']} | {c['priority_count']} |")
    lines += ['', f"共 {len(assigned)} 个独立动作进入至少一个候选类别，{len(unassigned)} 条尚未分配。",
              f"已实际保存 {sum(c['full_motion_files'] for c in summary)} 份完整 NPZ，动作数据共 {copied_bytes:,} 字节；多标签动作在不同类别各保存一份。",
              '未分配动作仍完整保存在 D 盘；清单见 ../data/indexes/cmu/unassigned_motions.csv。', '',
              '旧的 walking/running 等空目录属于初始通用实验占位，目前十类数据准备以本页为准。',
              '检索命中不代表符合完整类别定义或适合 G1；各目录 README 记录了判定限制。', '']
    (output/'README.md').write_text('\n'.join(lines), encoding='utf-8')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='Verified external dataset root containing CMU/')
    p.add_argument('--projects', type=Path, default=Path('projects'))
    p.add_argument('--index', type=Path, default=Path('data/indexes/cmu'))
    p.add_argument('--categories', type=Path, default=Path('configs/cmu_categories.json'))
    a = p.parse_args()
    result = prepare(a.root, a.projects, a.index, a.categories)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
