"""Select aligned human ranges, retarget full motion once, slice robot buffer, smooth, correct and mirror."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from my_tools.trim_smplx_npz import view
from scripts.smplx_to_robot_ranges import load_aligned_motion, retarget_full, save_trimmed

ROOT=Path(__file__).resolve().parent
SEARCH_ROOT=ROOT/'CMU'
OUTPUT_DIR=ROOT/'output_ranges'
ROBOT_NAME='unitree_g1'
SMOOTH_ENABLED=True
SMOOTH_ROOT_SIGMA=1.0
SMOOTH_ROTATION_SIGMA=1.0
SMOOTH_DOF_SIGMA=1.5
HAMPEL_ENABLED=True
HAMPEL_WINDOW=5
HAMPEL_THRESHOLD=3.0
HAMPEL_MIN_DEVIATION=0.05
def run(script,*args):
    env=os.environ.copy(); env['PYTHONPATH']=str(ROOT)+os.pathsep+env.get('PYTHONPATH','')
    subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,env=env,check=True)

def process(src,dest,start,end,q,fps):
    dest.mkdir(parents=True,exist_ok=True)
    name=f'{src.stem}_f{start:06d}-{end:06d}'
    final=dest/(name+'_mimic.pkl'); mirror=dest/(name+'_mimic_mirror.pkl')
    if final.exists() or mirror.exists():
        if input(f'[EXISTS] {name}: overwrite? (y/n): ').strip().lower()!='y': return False
    # Fresh temporary paths prevent accidentally reusing a previously saved result.
    with tempfile.TemporaryDirectory(prefix='clip_',dir=dest) as tmp:
        t=Path(tmp); raw=t/'raw.pkl'; smooth=t/'smooth.pkl'; corrected=t/'corrected.pkl'
        save_trimmed(q,fps,start,end,raw)
        inp=raw
        if SMOOTH_ENABLED or HAMPEL_ENABLED:
            args=['--robot_motion_path',raw,'--save_path',smooth,'--root_sigma',SMOOTH_ROOT_SIGMA if SMOOTH_ENABLED else 0,'--rotation_sigma',SMOOTH_ROTATION_SIGMA if SMOOTH_ENABLED else 0,'--dof_sigma',SMOOTH_DOF_SIGMA if SMOOTH_ENABLED else 0,'--hampel_window',HAMPEL_WINDOW,'--hampel_threshold',HAMPEL_THRESHOLD,'--hampel_min_deviation',HAMPEL_MIN_DEVIATION]
            if not HAMPEL_ENABLED: args.append('--no_hampel')
            run('my_tools/smooth_g1_pretrim.py',*args); inp=smooth
        run('my_tools/rotate_g1_pretrim.py','--robot_motion_path',inp,'--robot',ROBOT_NAME,'--save_path',corrected)
        if not corrected.is_file(): print('[SKIP] Correction not saved.'); return False
        while True:
            mode=input('Loop mode (clamp/wrap), q=skip clip: ').strip().lower()
            if mode=='q': return False
            if mode in ('clamp','wrap'): break
        out=t/final.name
        run('tools/gmr_to_mimickit/gmr_to_mimickit_pretrim.py','--input_file',corrected,'--output_file',out,'--loop',mode)
        mirrored=t/mirror.name
        if not out.is_file() or not mirrored.is_file(): raise RuntimeError('Converter did not produce original AND mirror; use existing mirror-enabled converter')
        # Keep all accepted intermediate artifacts for debugging.
        for a,b in [(raw,dest/(name+'_gmr.pkl')),(corrected,dest/(name+'_corrected.pkl')),(out,final),(mirrored,mirror)]+([(smooth,dest/(name+'_smoothed.pkl'))] if smooth.is_file() else []):
            os.replace(a,b)
        print(f'[DONE] {final}\n       {mirror}',flush=True)
        return True

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('source',nargs='?',type=Path,default=SEARCH_ROOT); p.add_argument('--output',type=Path,default=OUTPUT_DIR); p.add_argument('--body_models',type=Path,default=ROOT/'assets/body_models'); p.add_argument('--speed',type=float,default=1); p.add_argument('--up',choices=['z','y'],default='z'); p.add_argument('--no-follow',action='store_true'); a=p.parse_args()
    source=a.source.resolve(); output=a.output.resolve(); models=a.body_models.resolve()
    if not np.isfinite(a.speed) or a.speed<=0: p.error('speed must be positive')
    if source.is_dir():
        if source==output: p.error('Source and output must differ')
        files=sorted((f for f in source.rglob('*') if f.is_file() and f.suffix.lower()=='.npz' and not f.resolve().is_relative_to(output)),key=lambda f:f.as_posix().casefold()); base=source
    else: files=[source] if source.is_file() and source.suffix.lower()=='.npz' else []; base=source.parent
    if not files: p.error('No NPZ files found')
    print('''\n========== GMR FPS変換後の人体モーション選別 / 操作案内 ==========
Space/Enter: 再生 / 停止   Left/Right: 1フレーム移動
Home/End: 先頭 / 末尾   Slider: フレーム移動
[ / ] : 開始 / 終了フレーム設定 (0始まり・両端含む)
V: 選択区間ループ試験再生 / 全体再生に戻る
A: 区間を追加 (複数登録可)   U: 最後の登録を取り消す
R: 選択範囲を全体に戻す (登録済み範囲は維持)
S: 登録済み全区間を確定して処理開始
N / ウィンドウを閉じる: 保存せず次のNPZへ
Esc: バッチ終了   F: カメラ追従 ON/OFF (初期ON)
※ キー操作はMatplotlibウィンドウ上で行います。
==============================================''',flush=True)
    done=0
    for i,src in enumerate(files,1):
        print(f'[{i}/{len(files)}] {src}',flush=True)
        try:
            frames,fps,height,joints,parents=load_aligned_motion(src,models)
            if fps is None or not np.isfinite(fps) or fps<=0: raise ValueError('Invalid source FPS')
            action,ranges=view(joints,parents,fps,f'[{i}/{len(files)}] {src.relative_to(base)}',a.speed,a.up,not a.no_follow)
        except Exception as exc: print(f'[SKIP] {exc}'); continue
        if action=='quit': break
        if action!='process':
            del frames,joints,parents
            continue
        del joints,parents
        try:
            q=retarget_full(frames,height,ROBOT_NAME)
        except Exception as exc:
            print(f'[ERROR] Full retarget failed: {exc}',flush=True); continue
        finally:
            del frames
        for start,end in ranges:
            while True:
                try:
                    done+=int(process(src,output/src.relative_to(base).parent,start,end,q,fps)); break
                except (Exception,) as exc:
                    print(f'[ERROR] {src.name} {start}..{end}: {exc}')
                    if input('Retry clip? (y/n): ').strip().lower()!='y': break
        del q
    print(f'[FINISHED] {done} saved clips (each with mirror)')
if __name__=='__main__': main()
