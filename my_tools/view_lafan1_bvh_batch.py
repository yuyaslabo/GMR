#!/usr/bin/env python
"""Read-only LAFAN1 BVH motion viewer (no robot retargeting)."""
import argparse
import sys
from pathlib import Path
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, HERE.parent) if (p / 'general_motion_retargeting').is_dir()), HERE)
sys.path.insert(0, str(ROOT))


def load_motion(path, scale=0.01):
    """Read BVH hierarchy and channels; perform FK in the original coordinate system."""
    import re
    from scipy.spatial.transform import Rotation
    raw = path.read_text(encoding='utf-8-sig')
    parts = re.split(r'^\s*MOTION\s*$', raw, maxsplit=1, flags=re.M | re.I)
    if len(parts) != 2:
        raise ValueError('Missing MOTION section')
    tokens = iter(re.findall(r'[^\s{}]+|[{}]', parts[0]))
    def expect(value):
        token = next(tokens)
        if token.lower() != value.lower():
            raise ValueError(f'Expected {value}, got {token}')
    parents, offsets, channels = [], [], []
    def node(parent, kind):
        next(tokens)  # joint name or "Site"
        idx = len(parents)
        parents.append(parent); offsets.append(None); channels.append([])
        expect('{')
        while True:
            t = next(tokens).lower()
            if t == '}': break
            if t == 'offset': offsets[idx] = [float(next(tokens)) for _ in range(3)]
            elif t == 'channels': channels[idx] = [next(tokens).lower() for _ in range(int(next(tokens)))]
            elif t in ('joint', 'end'): node(idx, t)
            else: raise ValueError(f'Unexpected hierarchy token: {t}')
        if offsets[idx] is None: raise ValueError('Missing OFFSET')
    expect('HIERARCHY'); expect('ROOT'); node(-1, 'root')
    if next(tokens, None) is not None: raise ValueError('Unexpected trailing hierarchy data')
    m = re.match(r'\s*Frames\s*:\s*(\d+)\s+Frame\s+Time\s*:\s*(\S+)\s*', parts[1], re.I)
    if not m: raise ValueError('Missing Frames / Frame Time header')
    n, dt = int(m[1]), float(m[2])
    if n < 1 or not np.isfinite(dt) or dt <= 0: raise ValueError('Invalid frame count or time')
    width = sum(map(len, channels))
    values = np.fromstring(parts[1][m.end():], sep=' ', dtype=np.float64)
    if values.size != n * width or not np.isfinite(values).all():
        raise ValueError(f'Invalid motion data: expected {n*width} values, got {values.size}')
    values = values.reshape(n, width)
    joints = np.empty((n, len(parents), 3), dtype=np.float64)
    rotations = np.empty((n, len(parents), 3, 3), dtype=np.float64)
    k = 0
    for i, parent in enumerate(parents):
        pos = np.broadcast_to(offsets[i], (n, 3)).copy()
        rot = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        for ch in channels[i]:
            axis = 'xyz'.index(ch[0])
            if ch.endswith('position'):
                # Honor the declared transform order (standard BVH has translations first).
                pos += rot[:, :, axis] * values[:, k, None]
            elif ch.endswith('rotation'):
                rot = rot @ Rotation.from_euler(ch[0], values[:, k, None], degrees=True).as_matrix()
            else: raise ValueError(f'Unsupported channel: {ch}')
            k += 1
        if parent < 0:
            joints[:, i] = pos; rotations[:, i] = rot
        else:
            joints[:, i] = joints[:, parent] + np.einsum('nij,nj->ni', rotations[:, parent], pos)
            rotations[:, i] = rotations[:, parent] @ rot
    return joints * scale, np.asarray(parents), 1.0 / dt

def view(joints, parents, fps, name, speed=1.0, up='y', follow=True, batch=False):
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
SEARCH_ROOT = ROOT / 'lafan1'

def collect_files(path):
    if path.is_file() and path.suffix.lower() == '.bvh':
        return [path]
    if path.is_dir():
        return sorted((f for f in path.rglob('*') if f.is_file() and f.suffix.lower() == '.bvh'),
                      key=lambda f: (f.relative_to(path).as_posix().casefold(), f.as_posix()))
    return []

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bvh', nargs='?', type=Path)
    p.add_argument('--bvh_file', type=Path)
    p.add_argument('--scale', type=float, default=0.01, help='BVH length units to metres (LAFAN1: centimetres)')
    p.add_argument('--fps', type=float, help='Override source FPS if absent or incorrect')
    p.add_argument('--speed', type=float, default=1.0)
    p.add_argument('--up', choices=['z','y'], default='y')
    camera = p.add_mutually_exclusive_group()
    camera.add_argument('--follow', dest='follow', action='store_true')
    camera.add_argument('--no-follow', dest='follow', action='store_false')
    p.set_defaults(follow=True)
    a=p.parse_args(); path=a.bvh_file or a.bvh or SEARCH_ROOT
    if not np.isfinite(a.scale) or a.scale<=0: p.error('--scale must be positive')
    if not np.isfinite(a.speed) or a.speed<=0: p.error('--speed must be positive')
    if a.fps is not None and (not np.isfinite(a.fps) or a.fps<=0): p.error('--fps must be positive')
    files = collect_files(path)
    if not files: p.error(f'No BVH files found: {path}')
    batch = path.is_dir()
    print(f'Found {len(files)} BVH file(s): {path}')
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
            joints, parents, source_fps = load_motion(current, a.scale)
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
