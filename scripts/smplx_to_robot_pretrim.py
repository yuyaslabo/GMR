"""Retarget an already cropped SMPL-X NPZ, without a second trimming UI."""
import argparse
from pathlib import Path
import pickle
import numpy as np

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smplx_file',required=True)
    parser.add_argument('--robot',default='unitree_g1')
    parser.add_argument('--save_path',required=True)
    parser.add_argument('--body_models',type=Path,default=Path(__file__).resolve().parents[1]/'assets/body_models')
    args=parser.parse_args()
    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    from general_motion_retargeting.utils.smpl import load_smplx_file,get_smplx_data_offline_fast
    data,model,output,height=load_smplx_file(args.smplx_file,args.body_models)
    frames,fps=get_smplx_data_offline_fast(data,model,output,tgt_fps=30)
    if len(frames)==0: raise ValueError('No aligned frames')
    retarget=GMR(actual_human_height=height,src_human='smplx',tgt_robot=args.robot)
    poses=[]
    for i,frame in enumerate(frames):
        poses.append(np.asarray(retarget.retarget(frame)).copy())
        if i%100==0: print(f'[GMR] {i+1}/{len(frames)}',flush=True)
    q=np.stack(poses)
    if q.shape!=(len(frames),36) or not np.isfinite(q).all(): raise ValueError(f'Invalid G1 qpos: {q.shape}')
    out=dict(fps=fps,root_pos=q[:,:3],root_rot=q[:,[4,5,6,3]],dof_pos=q[:,7:],local_body_pos=None,link_body_list=None)
    path=Path(args.save_path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f: pickle.dump(out,f)
    print(f'[SAVE] {path} ({len(q)} frames @ {fps} FPS)')
if __name__=='__main__': main()
