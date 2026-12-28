"""GMR full-motion retarget + inclusive buffer slicing, based on existing smplx_to_robot.py."""
import pickle
from pathlib import Path
import numpy as np


def load_aligned_motion(path, models):
    from general_motion_retargeting.utils.smpl import load_smplx_file, get_smplx_data_offline_fast
    data, model, output, height = load_smplx_file(str(path), Path(models))
    frames, fps = get_smplx_data_offline_fast(data, model, output, tgt_fps=30)
    if not len(frames) or not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid aligned motion')
    # SMPL-X joint names and kinematic parents are in matching model order.
    from smplx.joint_names import JOINT_NAMES
    parents = model.parents
    parents = np.asarray(parents.detach().cpu() if hasattr(parents, 'detach') else parents, dtype=int).reshape(-1)
    names = list(JOINT_NAMES[:len(parents)])
    # Draw the same human positions that GMR will consume, not independently resampled data.
    indices = [i for i, name in enumerate(names) if name in frames[0]]
    if not indices or indices[0] != 0:
        raise ValueError('GMR frames do not contain the expected SMPL-X pelvis')
    mapping = {old: new for new, old in enumerate(indices)}
    links = []
    for i in indices:
        p = int(parents[i])
        while p >= 0 and p not in mapping:
            p = int(parents[p])
        links.append(mapping.get(p, -1))
    joints = np.asarray([[frame[names[i]][0] for i in indices] for frame in frames], dtype=float)
    if joints.shape != (len(frames), len(indices), 3) or not np.isfinite(joints).all():
        raise ValueError(f'Invalid aligned joints: {joints.shape}')
    return frames, float(fps), height, joints, np.asarray(links)


def retarget_full(frames, height, robot):
    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    retarget = GMR(actual_human_height=height, src_human='smplx', tgt_robot=robot)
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
