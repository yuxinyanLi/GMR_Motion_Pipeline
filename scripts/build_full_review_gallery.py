"""Build the local ten-category gallery from integrity-checked complete videos."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
CATEGORIES=['01 助跑后空翻','02 原地后空翻','03 360° 翻转','04 180° 翻转','05 侧空翻',
            '06 连续空翻','07 侧滚翻','08 立定跳远','09 助跑跳跃','10 跌倒与自主起身']


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,default=PROJECT/'data/indexes/retargeting/run_20261212_projects_v1/index.json')
    p.add_argument('--screen',type=Path,default=PROJECT/'evaluation/reports/projects_g1_screen_v1.json')
    p.add_argument('--output',type=Path,default=PROJECT/'visualization/demos/full-review')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    index=json.loads(args.index.read_text(encoding='utf-8'))
    screen=json.loads(args.screen.read_text(encoding='utf-8'))
    if screen['index_sha256']!=sha(args.index):raise ValueError('Screening and index versions differ')
    by_source={r['source_sha256']:r for r in screen['motions']};items=[];checked={}
    def link(path):return Path(os.path.relpath(path,args.output)).as_posix()
    for row in index:
        folder=PROJECT/row['output_dir']/'visualization_full_v1'
        meta=json.loads((folder/'review.json').read_text(encoding='utf-8'))
        for name,digest in meta['files_sha256'].items():
            if sha(folder/name)!=digest:raise ValueError(f'Visualization changed: {folder/name}')
        if meta['status']!='complete_all_export_frames' or meta['frames']!=row['frames'] or meta['fps']!=row['output_fps']:
            raise ValueError('Full-frame visualization coverage mismatch')
        original=PROJECT/row['output_dir']
        if sha(original/'trace.npz')!=meta['trace_sha256']:raise ValueError('Trace version mismatch')
        metric=by_source[row['source_sha256']]
        items.append({'key':row['category']+'/'+row['motion_id'],'category':row['category'],
            'motion_id':row['motion_id'],'frames':meta['frames'],'fps':meta['fps'],
            'first_source_frame':meta['first_source_frame'],
            'source_stride':json.loads((original/'report.json').read_text(encoding='utf-8'))['time']['stride'],
            'video':link(folder/'human_g1_60fps.mp4'),'poster':link(folder/'first.png'),
            'peak_image':link(folder/'peak.png'),'review':link(folder/'review.json'),
            'flagged':bool(metric['review_triggers']),
            'timing_conflict':row['timing_status']=='unverified_fps_conflict',
            **{k:metric[k] for k in ('max_joint_step_deg','peak_joint','peak_source_pair','peak_output_pair','max_root_step_m')}})
        checked[row['source_sha256']]={'frames':meta['frames'],'video_sha256':meta['files_sha256']['human_g1_60fps.mp4'],
            'max_human_fk_difference_m':meta['max_human_joint_difference_m'],'max_robot_fk_difference_m':meta['max_robot_fk_difference_m']}
    categories=[{'key':key,'name':name} for key,name in zip(sorted({r['category'] for r in index}),CATEGORIES)]
    data={'items':items,'categories':categories,'unique_motions':len(checked),
        'large_step_candidates':screen['counts']['any_large_step'],'timing_conflicts':screen['counts']['timing_conflict'],
        'screen_doc':link(PROJECT/'docs/质量排查/run_20261212_projects_v1/整体筛查与完整可视化.md'),
        'learning_record':link(PROJECT/'docs/质量排查/run_20261212_projects_v1/排查记录.md')}
    template=PROJECT/'visualization/templates/full-review.html'
    html=template.read_text(encoding='utf-8').replace('__REVIEW_DATA__',json.dumps(data,ensure_ascii=False).replace('<','\\u003c'))
    (args.output/'index.html').write_text(html,encoding='utf-8')
    manifest={'status':'complete','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'classified_videos':len(items),'unique_motions':len(checked),'unique_video_frames':sum(r['frames'] for r in checked.values()),
        'categories':{c['key']:sum(r['category']==c['key'] for r in items) for c in categories},
        'coverage':'Every saved 60 FPS retargeting frame, all ten candidate categories; no cropping',
        'quality_status':'pending_review','screen_sha256':sha(args.screen),'index_sha256':sha(args.index),
        'template_sha256':sha(template),'builder_sha256':sha(__file__),'html_sha256':sha(args.output/'index.html'),
        'max_human_fk_difference_m':max(r['max_human_fk_difference_m'] for r in checked.values()),
        'max_robot_fk_difference_m':max(r['max_robot_fk_difference_m'] for r in checked.values()),'items':items}
    (args.output/'gallery_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:manifest[k] for k in ('status','classified_videos','unique_motions','unique_video_frames')}))


if __name__=='__main__':main()
