"""Plot stored human/G1 FK traces and encode an offline skeleton preview."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import imageio.v2 as imageio


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    a=p.parse_args()
    report=json.loads((a.run/'report.json').read_text(encoding='utf-8'))
    with np.load(a.run/'trace.npz',allow_pickle=False) as z:
        human=z['human_positions_m']; robot=z['robot_positions_m']
        hp=z['human_parents']; rp=z['robot_parents']; t=z['timestamps_s']; q=z['qpos_wxyz']
    fig,axes=plt.subplots(2,1,figsize=(10,7),layout='constrained')
    axes[0].plot(t,q[:,2],label='G1 root z')
    axes[0].plot(t,human[:,0,2],label='Human pelvis z')
    axes[0].set(ylabel='World height (m)',title='Root height: different body scales are expected')
    axes[0].legend();axes[0].grid(alpha=.3)
    axes[1].plot(t,q[:,7:])
    axes[1].set(xlabel='Original motion time (s)',ylabel='G1 joint angle (rad)',title='29 joint trajectories; not a dynamics test')
    axes[1].grid(alpha=.3)
    fig.savefig(a.run/'diagnostics.png',dpi=160)
    plt.close(fig)
    fig=plt.figure(figsize=(10,5),layout='constrained')
    axes=[fig.add_subplot(121,projection='3d'),fig.add_subplot(122,projection='3d')]
    all_points=np.concatenate([human.reshape(-1,3),robot[:,1:].reshape(-1,3)])
    center=(all_points.min(axis=0)+all_points.max(axis=0))/2
    radius=max(float(np.ptp(all_points,axis=0).max())/2,.6)*1.1
    lines=[]
    for ax,parents,title in zip(axes,[hp,rp],['SMPL-X human FK','G1 robot FK (not physics)']):
        ax.set(title=title,xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)')
        ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius))
        ax.set_box_aspect((1,1,1));ax.view_init(elev=18,azim=135)
        pairs=[(j,int(parent)) for j,parent in enumerate(parents) if (parent>=0 if ax==axes[0] else parent>0)]
        lines.append([(j,parent,ax.plot([],[],[],color='tab:blue' if ax==axes[0] else 'tab:orange',linewidth=2)[0]) for j,parent in pairs])
    with imageio.get_writer(a.run/'human_g1_fk.mp4',fps=report['time']['target_fps'],macro_block_size=2) as writer:
        for i in range(len(t)):
            for positions,bones in zip([human,robot],lines):
                for j,parent,line in bones:
                    xyz=positions[i,[j,parent]]
                    line.set_data_3d(xyz[:,0],xyz[:,1],xyz[:,2])
            fig.suptitle(f'Source frame {int(i*report["time"]["stride"])} | t={t[i]:.3f}s | kinematic baseline')
            fig.canvas.draw()
            pixels=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()
            writer.append_data(pixels)
            if i==len(t)//2:fig.savefig(a.run/'human_g1_fk.png',dpi=140)
    plt.close(fig)
    print(f'Wrote diagnostics.png, human_g1_fk.png and human_g1_fk.mp4 in {a.run}')


if __name__=='__main__':
    main()
