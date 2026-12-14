"""Verify 90_19 native clock and every public C3D/NPZ marker coordinate."""
from datetime import datetime,timezone
import argparse,hashlib,json,struct,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from audit_cmu88_input import c3d


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--c3d',type=Path,default=ROOT/'evaluation/diagnostics/cmu90_19_source_c3d_v1/90_19.c3d');p.add_argument('--source',type=Path,default=ROOT/'projects/01_run_up_backflip/motions/90_19_stageii.npz');p.add_argument('--output',type=Path,default=ROOT/'evaluation/reports/cmu90_19_clock_verified_v1.json');a=p.parse_args()
    raw=a.c3d;source=a.source;output=a.output
    if output.exists():raise FileExistsError(output)
    data=raw.read_bytes();start=(data[0]-1)*512;pos=start+4;groups={};parameters={}
    while True:
        n,g=struct.unpack_from('<bb',data,pos)
        if not n:break
        pos+=2;name=data[pos:pos+abs(n)].decode('ascii');pos+=abs(n)
        offset=struct.unpack_from('<h',data,pos)[0];following=pos+offset;pos+=2
        if g<0:groups[-g]=name
        else:
            kind,ndim=struct.unpack_from('<bB',data,pos);pos+=2;dims=list(data[pos:pos+ndim]);pos+=ndim
            count=int(np.prod(dims)) if dims else 1;parameters[g,name]=data[pos:pos+abs(kind)*count]
        if not offset:break
        assert following>pos;pos=following
    gid=next(g for g,name in groups.items() if name=='POINT')
    rate=struct.unpack('<f',parameters[gid,'RATE'])[0];header=struct.unpack_from('<f',data,20)[0]
    assert rate==header==120. and parameters[gid,'UNITS'].strip()==b'mm'
    labels,points,first=c3d(raw)
    with np.load(source,allow_pickle=False) as z:
        names=z['labels'].tolist();markers=z['markers'];fps=float(z['mocap_frame_rate']);frames=len(z['poses'])
    matched=points[:,[labels.index(n) for n in names],:3].astype(float)/1000
    assert fps==120. and frames==len(points) and np.array_equal(matched,markers)
    r={'created_at_utc':datetime.now(timezone.utc).isoformat(),'status':'native_clock_verified_120fps',
        'source_url':f'https://mocap.cs.cmu.edu/subjects/{source.name.split("_")[0]}/{source.name.removesuffix("_stageii.npz")}.c3d','c3d_sha256':sha(raw),'npz_sha256':sha(source),'code_sha256':sha(__file__),
        'header_rate':header,'POINT_RATE':rate,'npz_declared_fps':fps,'frames':frames,'c3d_absolute_frame_range':[first,first+frames-1],
        'matched_marker_count':len(names),'matched_coordinates':int(matched.size),'marker_difference_max_m':float(np.abs(matched-markers).max()),
        'output_sampling':{'fps':60,'stride':2,'source_indices_first_last':[0,2*((frames-1)//2)],'output_frames':len(range(0,frames,2)),'timestamp_span_s':2*((frames-1)//2)/120},
        'limitations':['Clock verification does not establish marker accuracy, human fit accuracy or motion quality','No input or previous report modified']}
    output.write_text(json.dumps(r,indent=2),encoding='utf-8');print(json.dumps(r,indent=2))


if __name__=='__main__':main()
