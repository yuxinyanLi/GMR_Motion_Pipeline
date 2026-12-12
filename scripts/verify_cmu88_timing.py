"""Verify 88_05's original C3D clock and copy a metadata-only corrected NPZ.

Restricted to this Intel, floating-point, no-analog C3D. Marker equality is
checked for every sample, with explicit CMU-to-AMASS label aliases. No pickle
metadata is evaluated; all untouched NPY entries are copied byte-for-byte.
"""
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import zipfile
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    raw=PROJECT/'evaluation/diagnostics/group01_source_c3d_v1/88_05.c3d'
    source=PROJECT/'projects/01_run_up_backflip/motions/88_05_stageii.npz'
    output=PROJECT/'projects/01_run_up_backflip/derived/cmu_88_05/timing_60fps_v1'
    if output.exists():raise FileExistsError('Keep previous derived inputs')
    data=raw.read_bytes();base=(data[0]-1)*512
    if data[1]!=80 or data[base+3]!=84:raise ValueError('Unsupported C3D encoding')
    groups={};parameters={};pos=base+4
    while pos<len(data):
        n,g=struct.unpack_from('<bb',data,pos)
        if not n:break
        pos+=2;name=data[pos:pos+abs(n)].decode('ascii');pos+=abs(n)
        offset=struct.unpack_from('<h',data,pos)[0];following=pos+offset;pos+=2
        if g<0:groups[-g]=name
        else:
            kind,ndim=struct.unpack_from('<bB',data,pos);pos+=2
            dims=list(data[pos:pos+ndim]);pos+=ndim
            count=int(np.prod(dims)) if dims else 1
            parameters[g,name]=(kind,dims,data[pos:pos+abs(kind)*count])
        if not offset:break
        if following<=pos:raise ValueError('Invalid parameter record offset')
        pos=following
    gid=next(g for g,n in groups.items() if n=='POINT')
    header_rate=struct.unpack_from('<f',data,20)[0]
    point_rate=struct.unpack('<f',parameters[gid,'RATE'][2])[0]
    first,last=struct.unpack_from('<HH',data,6);nframes=last-first+1
    points=struct.unpack_from('<H',data,2)[0]
    if header_rate!=60. or point_rate!=60.:raise ValueError('Clock evidence changed')
    if struct.unpack_from('<H',data,4)[0]!=0 or struct.unpack_from('<f',data,12)[0]>=0:raise ValueError('Unsupported analog/integer C3D')
    if parameters[gid,'UNITS'][2].strip()!=b'mm':raise ValueError('Unsupported marker units')
    _,dims,payload=parameters[gid,'LABELS'];width=dims[0]
    raw_labels=[payload[i:i+width].decode('ascii').strip() for i in range(0,len(payload),width)]
    aliases={'RBAC':'RBAK','LWRA':'LIWR','LWRB':'LOWR','RWRA':'RIWR','RWRB':'ROWR'}
    labels=[aliases.get(n.split(':')[-1],n.split(':')[-1]) for n in raw_labels]
    start=(struct.unpack_from('<H',data,16)[0]-1)*512
    observations=np.frombuffer(data,dtype='<f4',offset=start,count=nframes*points*4).reshape(nframes,points,4)
    with np.load(source,allow_pickle=False) as z:
        marker_labels=z['labels'].tolist();markers=z['markers'];old_rate=float(z['mocap_frame_rate'])
        pose_count=len(z['poses'])
    columns=[labels.index(n) for n in marker_labels]
    selected=observations[:,columns,:3].astype(np.float64)/1000
    if pose_count!=nframes or markers.shape!=selected.shape or not np.array_equal(selected,markers):
        raise ValueError('No exact native-frame correspondence; do not correct timing')
    output.mkdir(parents=True,exist_ok=False);derived=output/source.name
    changes={'mocap_frame_rate.npy':np.array(point_rate,dtype=np.float64),
             'mocap_time_length.npy':np.array(nframes/point_rate,dtype=np.float64)}
    untouched={}
    with zipfile.ZipFile(source) as src,zipfile.ZipFile(derived,'w') as dst:
        for entry in src.infolist():
            value=src.read(entry.filename)
            if entry.filename in changes:
                stream=io.BytesIO();np.save(stream,changes[entry.filename],allow_pickle=False);value=stream.getvalue()
            else:untouched[entry.filename]=hashlib.sha256(value).hexdigest()
            dst.writestr(entry,value)
    with zipfile.ZipFile(derived) as z:
        for name,digest in untouched.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:raise ValueError('Non-timing source content changed')
    shutil.copyfile(PROJECT/'projects/01_run_up_backflip/LICENSE.txt',output/'LICENSE.txt')
    result={'status':'clock_verified_from_original_c3d','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'question':'Does the AMASS file use the original native marker sequence and an incorrect FPS declaration?',
        'hypothesis':'Identical marker samples and frame counts plus agreeing C3D rates establish the native clock without guessing from playback',
        'source_url':'https://mocap.cs.cmu.edu/subjects/88/88_05.c3d',
        'c3d_path':str(raw.relative_to(PROJECT)),'c3d_sha256':sha(raw),'header_rate':header_rate,'point_rate':point_rate,
        'c3d_absolute_frame_range':[first,last],'frames':nframes,'c3d_marker_count':points,
        'matched_marker_count':len(marker_labels),'matched_coordinates':int(markers.size),
        'max_marker_difference_m':float(np.abs(selected-markers).max()),'label_aliases':aliases,
        'original_npz_sha256':sha(source),'original_npz_declared_fps':old_rate,
        'corrected_fps':point_rate,'corrected_timestamp_span_s':(nframes-1)/point_rate,
        'corrected_duration_count_over_rate_s':nframes/point_rate,
        'derived_path':str(derived.relative_to(PROJECT)),'derived_sha256':sha(derived),
        'changed_entries':list(changes),'untouched_npy_hashes':untouched,'code_sha256':sha(__file__),
        'limitations':['Clock verified for this source only; no automatic correction of other conflicted motions',
            'Exact marker correspondence does not establish that fitted wrist orientations are physically correct',
            'Original official NPZ remains unchanged; use the derived copy explicitly']}
    (output/'provenance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    audit=PROJECT/'evaluation/reports/cmu_88_05_timing_verified_v1.json'
    if audit.exists():raise FileExistsError('Preserve previous report')
    audit.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','frames','matched_marker_count','matched_coordinates','max_marker_difference_m','corrected_fps','corrected_timestamp_span_s','derived_path')},indent=2))


if __name__=='__main__':main()
