#!/usr/bin/env python
"""Read-only AMASS/SMPL-X motion viewer for GMR (no robot retargeting)."""
import argparse
import sys
from pathlib import Path
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, HERE.parent) if (p / 'general_motion_retargeting').is_dir()), HERE)
sys.path.insert(0, str(ROOT))


def load_motion(path, models):
    from general_motion_retargeting.utils.smpl import load_smplx_file
    data, model, output, _ = load_smplx_file(str(path), Path(models))
    def numpy(x):
        return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)
    joints = numpy(output.joints)
    parents = numpy(model.parents).astype(int).reshape(-1)
    if joints.ndim != 3 or joints.shape[-1] != 3 or len(joints) == 0:
        raise ValueError(f'Unexpected SMPL-X joints shape: {joints.shape}')
    n = min(joints.shape[1], len(parents))
    joints = joints[:, :n].copy()
    if not np.isfinite(joints).all():
        raise ValueError('Motion contains non-finite joint positions')
    with np.load(path, allow_pickle=False) as raw:
        fps = next((float(np.asarray(raw[k]).reshape(-1)[0]) for k in ('mocap_frame_rate', 'mocap_framerate', 'fps', 'frame_rate') if k in raw), None)
        if 'poses' in raw and len(raw['poses']) != len(joints):
            raise ValueError(f'Frame count mismatch: NPZ={len(raw["poses"])} SMPL-X={len(joints)}')
    return joints, parents[:n], fps


def view(joints, parents, fps, name, speed=1.0, up='z', follow=True, batch=False):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    # Display only: remap Y-up to Z-up if requested. No modification to file.
    if up == 'y':
        joints = joints[..., [0, 2, 1]].copy()
        joints[..., 1] *= -1
    edges = [(int(p), i) for i, p in enumerate(parents) if 0 <= p < len(parents) and p != i]
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    fig.subplots_adjust(bottom=.19)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=15, azim=-65)
    low = joints.min(axis=(0, 1)); high = joints.max(axis=(0, 1))
    radius = max(0.9, float((high-low).max())/2 + .1)
    center = (low+high)/2
    lines = Line3DCollection(joints[0][edges], linewidths=2, colors='#397baf')
    ax.add_collection3d(lines)
    dots, = ax.plot([], [], [], '.', color='#263746', markersize=4)
    slider = Slider(fig.add_axes([.16,.095,.71,.035]), 'Frame', 0, max(1,len(joints)-1), valinit=0, valstep=1)
    play = Button(fig.add_axes([.16,.025,.18,.045]), 'Pause')
    reset = Button(fig.add_axes([.37,.025,.18,.045]), 'Restart')
    track = Button(fig.add_axes([.58,.025,.24,.045]), 'Follow: ON' if follow else 'Follow: OFF')
    result = {'action': 'next'}
    def finish(action):
        result['action'] = action
        plt.close(fig)
    if batch:
        fig.text(.5, .155, 'N: Next | P: Previous | Esc: Quit batch', ha='center')
    state = {'playing': True, 'frame': 0, 'anchor': 0, 'time': time.monotonic(), 'internal': False, 'follow': follow}
    def draw(i):
        i = int(np.clip(i,0,len(joints)-1)); state['frame']=i
        p = joints[i]; lines.set_segments(p[edges]); dots.set_data_3d(*p.T)
        c = center.copy(); r = radius
        if state['follow']:
            c[:2] = p[0,:2]; r = max(.9, (high[2]-low[2])/2+.1)
        ax.set_xlim(c[0]-r,c[0]+r); ax.set_ylim(c[1]-r,c[1]+r); ax.set_zlim(c[2]-r,c[2]+r)
        ax.set_title(f'{name}\nFrame {i+1}/{len(joints)} | {i/fps:.2f} s | {fps:g} FPS | {speed:g}x')
        fig.canvas.draw_idle()
    def seek(i):
        state['anchor']=int(np.clip(i,0,len(joints)-1)); state['time']=time.monotonic()
        state['internal']=True
        slider.set_val(state['anchor']); state['internal']=False
        draw(state['anchor'])
    def slider_changed(i):
        if not state['internal']:
            state['playing']=False; play.label.set_text('Play'); seek(i)
    def toggle(_=None):
        state['playing']=not state['playing']; state['anchor']=state['frame']; state['time']=time.monotonic()
        play.label.set_text('Pause' if state['playing'] else 'Play'); fig.canvas.draw_idle()
    def toggle_follow(_=None):
        state['follow']=not state['follow']; track.label.set_text('Follow: ON' if state['follow'] else 'Follow: OFF'); draw(state['frame'])
    def tick():
        if state['playing']:
            i=(state['anchor']+int((time.monotonic()-state['time'])*fps*speed))%len(joints)
            if i!=state['frame']:
                state['internal']=True; slider.set_val(i); state['internal']=False; draw(i)
    def key(e):
        if e.key in (' ', 'enter'): toggle()
        elif e.key in ('left','right','home','end'):
            state['playing']=False; play.label.set_text('Play')
            seek({'left':state['frame']-1,'right':state['frame']+1,'home':0,'end':len(joints)-1}[e.key])
        elif e.key=='f': toggle_follow()
        elif e.key=='n' and batch: finish('next')
        elif e.key=='p' and batch: finish('previous')
        elif e.key=='escape': finish('quit')
    slider.on_changed(slider_changed); play.on_clicked(toggle); reset.on_clicked(lambda _: seek(0)); track.on_clicked(toggle_follow)
    fig.canvas.mpl_connect('key_press_event',key)
    timer=fig.canvas.new_timer(interval=15); timer.add_callback(tick); timer.start()
    fig.canvas.mpl_connect('close_event',lambda _: timer.stop())
    draw(0); plt.show(block=True)
    timer.stop()
    return result['action']


# Default search directory (relative to GMR root).
SEARCH_ROOT = ROOT / 'CMU'

def collect_files(path):
    if path.is_file() and path.suffix.lower() == '.npz':
        return [path]
    if path.is_dir():
        return sorted((f for f in path.rglob('*') if f.is_file() and f.suffix.lower() == '.npz'),
                      key=lambda f: (f.relative_to(path).as_posix().casefold(), f.as_posix()))
    return []

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('npz', nargs='?', type=Path)
    p.add_argument('--smplx_file', type=Path)
    p.add_argument('--body_models', type=Path, default=ROOT/'assets'/'body_models')
    p.add_argument('--fps', type=float, help='Override source FPS if absent or incorrect')
    p.add_argument('--speed', type=float, default=1.0)
    p.add_argument('--up', choices=['z','y'], default='z')
    camera = p.add_mutually_exclusive_group()
    camera.add_argument('--follow', dest='follow', action='store_true')
    camera.add_argument('--no-follow', dest='follow', action='store_false')
    p.set_defaults(follow=True)
    a=p.parse_args(); path=a.smplx_file or a.npz or SEARCH_ROOT
    if not np.isfinite(a.speed) or a.speed<=0: p.error('--speed must be positive')
    if a.fps is not None and (not np.isfinite(a.fps) or a.fps<=0): p.error('--fps must be positive')
    files = collect_files(path)
    if not files: p.error(f'No NPZ files found: {path}')
    batch = path.is_dir()
    print(f'Found {len(files)} NPZ file(s): {path}')
    print("\n========== Viewer 操作案内 ==========")
    if batch:
        print("N          : 次のモーション")
        print("P          : 前のモーション")
    print("Space/Enter: 再生 / 一時停止")
    print("Left/Right : 1フレーム戻る / 進む")
    print("Home/End   : 最初 / 最後のフレーム")
    print("F          : カメラ追従 ON / OFF")
    print("Slider     : フレーム移動")
    print("Restart    : 最初のフレームへ")
    print("Esc        : ビューアー全体を終了")
    if batch:
        print("Window Close: 次のモーション")
    print(f"Camera Follow: {'ON' if a.follow else 'OFF'}")
    print("※ キー操作はビューアーウィンドウ上で行ってください。")
    print("=====================================\n", flush=True)
    i = 0
    failed = set()
    while 0 <= i < len(files):
        current = files[i]
        name = str(current.relative_to(path)) if batch else current.name
        print(f'[{i+1}/{len(files)}] {current}', flush=True)
        try:
            joints, parents, source_fps = load_motion(current, a.body_models)
            fps = a.fps if a.fps is not None else source_fps
            if fps is None or not np.isfinite(fps) or fps <= 0:
                raise ValueError('FPS missing or invalid; specify --fps')
        except Exception as exc:
            if not batch: raise
            print(f'[SKIP] {current}: {exc}', flush=True)
            failed.add(current)
            i += 1
            continue
        print(f'  {len(joints)} frames, {fps:g} FPS, {len(joints)/fps:.2f} s, {joints.shape[1]} joints')
        action = view(joints, parents, fps, f'[{i+1}/{len(files)}] {name}', a.speed, a.up, a.follow, batch)
        if action == 'quit': break
        if action == 'previous':
            previous = i - 1
            while previous >= 0 and files[previous] in failed:
                previous -= 1
            i = max(0, previous) if previous >= 0 else i
        else:
            i += 1
    print(f'Viewer finished. Skipped files: {len(failed)}')

if __name__=='__main__':
    main()
