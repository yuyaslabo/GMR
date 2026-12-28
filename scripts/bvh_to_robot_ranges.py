"""LAFAN1 full-motion retarget and inclusive buffer slicing using the original GMR API."""
import pickle
from pathlib import Path
import numpy as np


def load_motion(path, fps_override=None):
    from general_motion_retargeting.utils.lafan1 import load_bvh_file
    from my_tools.view_lafan1_bvh_batch import load_motion as load_raw_bvh
    # Preview original BVH FK, without retargeting or resampling.
    joints, parents, native_fps = load_raw_bvh(Path(path))
    frames, height = load_bvh_file(str(path), format='lafan1')
    if len(frames) != len(joints):
        raise ValueError(f'Frame count mismatch: BVH={len(joints)}, GMR={len(frames)}. Cannot safely map trim indices.')
    if len(frames) < 2:
        raise ValueError('At least two frames required')
    # LAFAN1 is normally 30 FPS; use the actual BVH frame time.
    fps = float(native_fps if fps_override is None else fps_override)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid FPS')
    # Remove rounding noise from common decimal BVH frame times.
    if fps_override is None and abs(fps - round(fps)) < 0.01:
        fps = float(round(fps))
    print(f'[BVH] {len(frames)} frames @ {fps:g} FPS', flush=True)
    return frames, fps, height, joints, parents


def retarget_full(frames, height, robot):
    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    retarget = GMR(actual_human_height=height, src_human='bvh_lafan1', tgt_robot=robot)
    all_qpos_list = []
    for i, frame in enumerate(frames):
        qpos = retarget.retarget(frame)
        all_qpos_list.append(np.asarray(qpos).copy())
        if i % 100 == 0 or i+1 == len(frames):
            print(f'[GMR] {i+1}/{len(frames)}', flush=True)
    q = np.stack(all_qpos_list)
    if q.shape != (len(frames), 36) or not np.isfinite(q).all():
        raise ValueError(f'Invalid G1 qpos: {q.shape}')
    return q


def save_trimmed(q, fps, start, end, path):
    if not 0 <= start < end < len(q):
        raise ValueError(f'Invalid inclusive trim: {start}..{end}')
    # Existing GMR trimming logic: slice the already retargeted buffer.
    qpos_list = q[start:end+1]
    motion_data = dict(fps=fps, root_pos=qpos_list[:,:3].copy(),
                       root_rot=qpos_list[:,[4,5,6,3]].copy(), dof_pos=qpos_list[:,7:].copy(),
                       local_body_pos=None, link_body_list=None)
    with open(path, 'wb') as f:
        pickle.dump(motion_data, f)
    print(f'[TRIM] {start}..{end} ({len(qpos_list)} frames @ {fps:g} FPS)', flush=True)
