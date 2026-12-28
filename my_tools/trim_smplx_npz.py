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


def view(joints, parents, fps, name, speed=1.0, up='z', follow=True):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button
    # Avoid default Matplotlib shortcuts conflicting with trim keys.
    for key in ('keymap.save','keymap.home','keymap.back','keymap.forward','keymap.pan','keymap.zoom','keymap.fullscreen','keymap.grid','keymap.quit','keymap.quit_all'):
        if key in plt.rcParams: plt.rcParams[key]=[]
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    # Display only: remap Y-up to Z-up if requested. No modification to file.
    if up == 'y':
        joints = joints[..., [0, 2, 1]].copy()
        joints[..., 1] *= -1
    edges = [(int(p), i) for i, p in enumerate(parents) if 0 <= p < len(parents) and p != i]
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    fig.subplots_adjust(bottom=.29)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=15, azim=-65)
    low = joints.min(axis=(0, 1)); high = joints.max(axis=(0, 1))
    radius = max(0.9, float((high-low).max())/2 + .1)
    center = (low+high)/2
    lines = Line3DCollection(joints[0][edges], linewidths=2, colors='#397baf')
    ax.add_collection3d(lines)
    dots, = ax.plot([], [], [], '.', color='#263746', markersize=4)
    slider = Slider(fig.add_axes([.16,.18,.71,.035]), 'Frame', 0, max(1,len(joints)-1), valinit=0, valstep=1)
    play = Button(fig.add_axes([.05,.11,.18,.045]), 'Pause')
    reset = Button(fig.add_axes([.26,.11,.18,.045]), 'Restart')
    track = Button(fig.add_axes([.47,.11,.25,.045]), 'Follow: ON' if follow else 'Follow: OFF')
    result = {'action': 'skip', 'ranges': []}
    ranges = []
    selection = {'start': 0, 'end': len(joints)-1, 'preview': False}
    status = fig.text(.5,.245,'',ha='center',fontsize=10)
    buttons = []
    spans = []
    summary = fig.text(.5,.225,'',ha='center',fontsize=8)
    def finish(action):
        if action == 'process' and not ranges:
            print('[INFO] Add at least one range (A) before processing.')
            return
        result.update(action=action, ranges=list(ranges) if action=='process' else [])
        plt.close(fig)
    def refresh():
        status.set_text(f"Range [{selection['start']} - {selection['end']}] | Added: {len(ranges)} | " + ('PREVIEW' if selection['preview'] else 'FULL'))
        for patch in spans: patch.remove()
        spans.clear()
        for a,b in ranges: spans.append(slider.ax.axvspan(a,b,color='#27965a',alpha=.28,zorder=0))
        a,b=selection['start'],selection['end']
        if a<=b: spans.append(slider.ax.axvspan(a,b,color='#d99535',alpha=.22,zorder=0))
        summary.set_text('Added: '+', '.join(f'{a}-{b}' for a,b in ranges[-6:]) if ranges else 'No saved ranges')
        fig.canvas.draw_idle()
    def mark(which):
        selection[which] = state['frame']; selection['preview']=False
        state['playing']=False; play.label.set_text('Play'); seek(state['frame']); refresh()
    def valid():
        if selection['end'] <= selection['start']:
            print('[ERROR] End must be greater than Start.')
            return False
        return True
    def preview():
        if selection['preview']:
            selection['preview']=False; seek(state['frame']); refresh(); return
        if valid():
            selection['preview']=True; seek(selection['start']); state['playing']=True
            play.label.set_text('Pause'); refresh()
    def add():
        if not valid(): return
        pair=(selection['start'],selection['end'])
        if pair not in ranges:
            ranges.append(pair); print(f'[ADD {len(ranges)}] {pair[0]} - {pair[1]} ({(pair[1]-pair[0]+1)/fps:.2f}s)',flush=True)
        else: print('[INFO] Range already added.')
        refresh()
    def undo():
        if ranges: print(f'[REMOVE] {ranges.pop()}')
        refresh()
    def full():
        selection.update(start=0,end=len(joints)-1,preview=False); seek(0); refresh()
    for x,label,callback in [(.02,'Start [',lambda:mark('start')),(.18,'End ]',lambda:mark('end')),(.34,'Preview V',preview),(.50,'Add A',add),(.66,'Undo U',undo),(.82,'Process S',lambda:finish('process'))]:
        btn=Button(fig.add_axes([x,.035,.15,.048]),label); btn.on_clicked(lambda _,cb=callback:cb()); buttons.append(btn)
    skip=Button(fig.add_axes([.75,.11,.20,.045]),'Skip N'); skip.on_clicked(lambda _:finish('skip'))
    state = {'playing': True, 'frame': 0, 'anchor': 0, 'time': time.monotonic(), 'internal': False, 'follow': follow}
    def draw(i):
        i = int(np.clip(i,0,len(joints)-1)); state['frame']=i
        p = joints[i]; lines.set_segments(p[edges]); dots.set_data_3d(*p.T)
        c = center.copy(); r = radius
        if state['follow']:
            c[:2] = p[0,:2]; r = max(.9, (high[2]-low[2])/2+.1)
        ax.set_xlim(c[0]-r,c[0]+r); ax.set_ylim(c[1]-r,c[1]+r); ax.set_zlim(c[2]-r,c[2]+r)
        ax.set_title(f'{name}\nFrame {i}/{len(joints)-1} | {i/fps:.2f} s | {fps:g} FPS | {speed:g}x')
        fig.canvas.draw_idle()
    def seek(i):
        lo,hi=(selection['start'],selection['end']) if selection['preview'] else (0,len(joints)-1)
        state['anchor']=int(np.clip(i,lo,hi)); state['time']=time.monotonic()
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
            lo,hi=(selection['start'],selection['end']) if selection['preview'] else (0,len(joints)-1)
            i=lo+(state['anchor']-lo+int((time.monotonic()-state['time'])*fps*speed))%(hi-lo+1)
            if i!=state['frame']:
                state['internal']=True; slider.set_val(i); state['internal']=False; draw(i)
    def key(e):
        if e.key in (' ', 'enter'): toggle()
        elif e.key in ('left','right','home','end'):
            state['playing']=False; play.label.set_text('Play')
            seek({'left':state['frame']-1,'right':state['frame']+1,'home':0,'end':len(joints)-1}[e.key])
        elif e.key=='f': toggle_follow()
        elif e.key=='[': mark('start')
        elif e.key==']': mark('end')
        elif e.key=='v': preview()
        elif e.key=='a': add()
        elif e.key=='u': undo()
        elif e.key=='r': full()
        elif e.key=='s': finish('process')
        elif e.key=='n': finish('skip')
        elif e.key=='escape': finish('quit')
    slider.on_changed(slider_changed); play.on_clicked(toggle); reset.on_clicked(lambda _: seek(0)); track.on_clicked(toggle_follow)
    fig.canvas.mpl_connect('key_press_event',key)
    timer=fig.canvas.new_timer(interval=15); timer.add_callback(tick); timer.start()
    fig.canvas.mpl_connect('close_event',lambda _: timer.stop())
    refresh(); draw(0); plt.show(block=True)
    timer.stop()
    return result['action'], result['ranges']


