"""Join a historical CMU description index to the actual archive manifest.

Matches are multi-label candidates, never validated training labels.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import html


def canonical(clip):
    match = re.fullmatch(r'(\d+)_(\d+)', clip)
    return tuple(map(int, match.groups())) if match else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', type=Path, default=Path('data/indexes/cmu'))
    p.add_argument('--categories', type=Path, default=Path('configs/cmu_categories.json'))
    a = p.parse_args()
    config = json.loads(a.categories.read_text(encoding='utf-8'))
    patterns = {k: re.compile(v, re.I) for k, v in config['categories'].items()}
    descriptions = {}
    for line in (a.index/'reference/cmu-mocap-index-text.txt').read_text(encoding='utf-8-sig').splitlines():
        match = re.match(r'^(\d+_\d+)\s+(.+)$', line)
        if match:
            descriptions[canonical(match[1])] = match[2].strip()
    official_path = a.index/'reference/official-search.html'
    official = {}
    if official_path.exists():
        text = official_path.read_text(encoding='utf-8', errors='replace')
        for tr in re.findall(r'<TR\b[^>]*>(.*?)</TR>', text, re.I | re.S):
            cells = re.findall(r'<TD\b[^>]*>(.*?)</TD>', tr, re.I | re.S)
            clip = re.search(r'/subjects/\d+/(\d+_\d+)\.amc', tr, re.I)
            if clip and len(cells) >= 3:
                description = html.unescape(re.sub('<[^>]+>', '', cells[2])).strip()
                plain = [html.unescape(re.sub('<[^>]+>', '', c)).strip() for c in cells]
                official[canonical(clip[1])] = {'description': description,
                    'fps': float(plain[-2]) if re.fullmatch(r'\d+(?:\.\d+)?', plain[-2]) else None}
    counts = dict.fromkeys(patterns, 0)
    rows, missing = [], []
    for line in (a.index/'manifest.jsonl').read_text(encoding='utf-8').splitlines():
        motion = json.loads(line)
        if motion['kind'] != 'motion':
            continue
        key = canonical(motion['clip_id'])
        official_description = official.get(key, {}).get('description', '')
        description = official_description or descriptions.get(key, '')
        if not description:
            missing.append(motion['path'])
        categories = [k for k, pattern in patterns.items() if pattern.search(description)]
        for category in categories:
            counts[category] += 1
        rows.append({'motion_id': 'cmu:'+motion['clip_id'], 'relative_path': motion['path'],
                     'description': description, 'candidate_categories': ';'.join(categories),
                     'candidate_evidence': json.dumps({k: config.get('definitions', {}).get(k, {}).get('evidence_status', 'unreviewed') for k in categories}),
                     'review_status': 'unreviewed', 'frames': motion['frames'], 'fps': motion['fps'],
                     'original_cmu_fps': official.get(key, {}).get('fps', ''),
                     'description_source': 'https://mocap.cs.cmu.edu/search.php' if official_description else
                        ('https://github.com/una-dinosauria/cmu-mocap/blob/master/cmu-mocap-index-text.txt' if description else ''),
                     'duration_s': motion['duration_s'], 'sha256': motion['sha256']})
    with (a.index/'catalog.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_clip = {r['motion_id'][4:]: r for r in rows}
    shortlist, assessments = [], {}
    for category, definition in config.get('definitions', {}).items():
        selected = definition.get('priority_clips', [])
        absent = [clip for clip in selected if clip not in by_clip]
        if absent:
            raise ValueError(f'Shortlist contains files absent from archive: {absent}')
        for clip in selected:
            if category not in by_clip[clip]['candidate_categories'].split(';'):
                raise ValueError(f'Shortlist clip does not match retrieval rule: {category}/{clip}')
            shortlist.append({'target_id': definition['id'], 'category': category,
                              'name_zh': definition['name_zh'],
                              'evidence_status': definition['evidence_status'],
                              'caveat': definition['caveat'], **by_clip[clip]})
        assessments[category] = {**definition, 'retrieval_count': counts[category],
                                 'shortlist_count': len(selected), 'preview_verified_count': 0}
    if shortlist:
        with (a.index/'target_candidates.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(shortlist[0]))
            writer.writeheader()
            writer.writerows(shortlist)
    available = {canonical(clip) for clip in by_clip}
    reference_only = []
    reference_descriptions = {**descriptions, **{k: v['description'] for k, v in official.items() if v['description']}}
    for key, description in reference_descriptions.items():
        if key not in available and re.search(r'backflip|bkwd.*summersult|bck.*flp|\bflips?\b', description, re.I):
            reference_only.append({'clip_id': f'{key[0]:02d}_{key[1]:02d}',
                                   'description': description, 'available_in_archive': False})
    with (a.index/'reference_only_acrobatics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['clip_id', 'description', 'available_in_archive'])
        writer.writeheader()
        writer.writerows(reference_only)
    summary = {'category_definition_status': config['status'], 'motion_count': len(rows),
               'description_matches': len(rows)-len(missing), 'unmatched_paths': missing,
               'candidate_counts': counts, 'note': 'Multi-label regex candidates; no motion preview performed',
               'target_assessments': assessments,
               'reference_only_acrobatics': reference_only,
               'official_description_count': len(official),
               'fps_disagreement_count': sum(bool(r['original_cmu_fps']) and r['original_cmu_fps'] != r['fps'] for r in rows),
               'categories_sha256': hashlib.sha256(a.categories.read_bytes()).hexdigest()}
    (a.index/'categories.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
