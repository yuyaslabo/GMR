"""Offline Hampel and Gaussian smoothing of GMR motion PKL (xyzw quaternions)."""
import argparse
import pickle
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d


def hampel_filter(dof, fps, window=5, threshold=3.0, min_deviation=0.05):
    """Detect per-joint outliers with local median/MAD, interpolate flagged runs.

    window is the full window size at 30 FPS; min_deviation is in radians.
    Detection uses the original samples, never progressively modified samples.
    """
    if window < 3 or window % 2 != 1:
        raise ValueError('Hampel window must be odd and >= 3')
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Hampel threshold must be positive and finite')
    if not np.isfinite(min_deviation) or min_deviation <= 0:
        raise ValueError('Hampel minimum deviation must be positive and finite')
    n = len(dof)
    result = dof.copy()
    mask = np.zeros_like(dof, dtype=bool)
    radius = max(1, round((window // 2) * fps / 30.0))
    # Do not extrapolate at clip boundaries or process incomplete windows.
    for i in range(radius, n - radius):
        samples = dof[i-radius:i+radius+1]
        median = np.median(samples, axis=0)
        mad = np.median(np.abs(samples - median), axis=0)
        limit = np.maximum(threshold * 1.4826 * mad, min_deviation)
        mask[i] = np.abs(dof[i] - median) > limit
    for j in range(dof.shape[1]):
        bad = np.flatnonzero(mask[:, j])
        if bad.size:
            good = np.flatnonzero(~mask[:, j])
            result[bad, j] = np.interp(bad, good, dof[good, j])
    return result, mask


def smooth_motion(data, root_sigma=1.0, rotation_sigma=1.0, dof_sigma=1.5,
                  hampel_enabled=True, hampel_window=5, hampel_threshold=3.0,
                  hampel_min_deviation=0.05):
    fps = float(data['fps'])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid FPS')
    pos, rot, dof = (np.asarray(data[k], dtype=np.float64).copy()
                     for k in ('root_pos', 'root_rot', 'dof_pos'))
    n = len(pos)
    if not n or pos.shape != (n, 3) or rot.shape != (n, 4) or dof.ndim != 2 or len(dof) != n:
        raise ValueError('Invalid motion dimensions')
    if not all(np.isfinite(a).all() for a in (pos, rot, dof)):
        raise ValueError('Non-finite motion data')
    # Sigma values are expressed in frames at 30 FPS, scaled to actual FPS.
    def filt(a, sigma):
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError('Sigma must be finite and nonnegative')
        if sigma == 0 or n == 1:
            return a.copy()
        return gaussian_filter1d(a, sigma * fps / 30.0, axis=0, mode='nearest', truncate=3.0)

    norms = np.linalg.norm(rot, axis=1, keepdims=True)
    if np.any(norms < 1e-10):
        raise ValueError('Zero quaternion')
    rot /= norms
    # q and -q represent the same orientation. Align adjacent signs first.
    for i in range(1, n):
        if np.dot(rot[i-1], rot[i]) < 0:
            rot[i] *= -1
    filtered_rot = filt(rot, rotation_sigma)
    norms = np.linalg.norm(filtered_rot, axis=1, keepdims=True)
    if np.any(norms < 1e-10):
        raise ValueError('Quaternion averaging became degenerate; reduce rotation sigma')
    filtered_rot /= norms
    if hampel_enabled:
        dof, mask = hampel_filter(dof, fps, hampel_window, hampel_threshold,
                                  hampel_min_deviation)
        print(f'[HAMPEL] Replaced {mask.sum()} joint samples across {mask.any(axis=1).sum()} frames')
    result = dict(data)
    result.update(root_pos=filt(pos, root_sigma), root_rot=filtered_rot,
                  dof_pos=filt(dof, dof_sigma))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot_motion_path', required=True)
    parser.add_argument('--save_path', required=True)
    parser.add_argument('--root_sigma', type=float, default=1.0)
    parser.add_argument('--rotation_sigma', type=float, default=1.0)
    parser.add_argument('--dof_sigma', type=float, default=1.5)
    parser.add_argument('--no_hampel', action='store_true')
    parser.add_argument('--hampel_window', type=int, default=5)
    parser.add_argument('--hampel_threshold', type=float, default=3.0)
    parser.add_argument('--hampel_min_deviation', type=float, default=0.05)
    args = parser.parse_args()
    src, dst = Path(args.robot_motion_path), Path(args.save_path)
    if src.resolve() == dst.resolve():
        raise ValueError('Input and output must differ')
    with src.open('rb') as f:
        data = pickle.load(f)
    result = smooth_motion(data, args.root_sigma, args.rotation_sigma, args.dof_sigma,
                           not args.no_hampel, args.hampel_window,
                           args.hampel_threshold, args.hampel_min_deviation)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open('wb') as f:
        pickle.dump(result, f)
    print(f'[SMOOTH] Frames={len(result["root_pos"])}, FPS={result["fps"]}, '
          f'sigma(root/rot/dof)={args.root_sigma}/{args.rotation_sigma}/{args.dof_sigma} @30fps')
    print(f'[SAVE] {dst}')


if __name__ == '__main__':
    main()
