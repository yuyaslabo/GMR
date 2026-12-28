```python
import argparse
import os
import pickle
import queue
import threading
import time
import pathlib

import numpy as np
from scipy.spatial.transform import Rotation as R
from rich import print

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.smpl import (
    load_smplx_file,
    get_smplx_data_offline_fast,
)


def calculate_yaw_offset(qpos_list, start_frame, end_frame, manual_deg=None):
    """トリミング範囲の先頭フレーム群から回転補正量を計算する。"""
    if manual_deg is not None:
        return np.radians(manual_deg)

    segment = qpos_list[start_frame:end_frame + 1]
    if len(segment) == 0:
        raise ValueError("トリミング範囲が空です。")

    max_check = 60 if len(segment) >= 120 else 30
    check_frames = min(max_check, len(segment), max(1, len(segment) // 2))

    yaw_list = []
    for qpos in segment[:check_frames]:
        # GMRのqposはwxyz、SciPyはxyzw
        rot = R.from_quat(qpos[3:7][[1, 2, 3, 0]])
        yaw_list.append(rot.as_euler("xyz")[2])

    avg_cos = np.mean(np.cos(yaw_list))
    avg_sin = np.mean(np.sin(yaw_list))
    yaw_avg = np.arctan2(avg_sin, avg_cos)

    # 従来の実績あるロジック：平均Yawを90度方向に合わせる
    yaw_offset = np.pi / 2.0 - yaw_avg
    yaw_offset = (yaw_offset + np.pi) % (2.0 * np.pi) - np.pi

    print(
        f"[自動補正] 平均Yaw={np.degrees(yaw_avg):.1f}° / "
        f"補正量={np.degrees(yaw_offset):.1f}° / "
        f"解析={check_frames}F"
    )
    return yaw_offset


def correct_motion(qpos_list, start_frame, end_frame, yaw_offset):
    """元データを変更せず、回転補正と先頭XY原点戻しを適用する。"""
    corrected = [q.copy() for q in qpos_list]

    r_offset = R.from_euler("z", yaw_offset)
    rot_matrix_2d = r_offset.as_matrix()[:2, :2]

    # 全フレームのルート位置をワールドZ軸まわりに回転
    for qpos in corrected:
        qpos[:2] = rot_matrix_2d @ qpos[:2]

    # トリミング開始フレームをXY原点にする
    origin_xy = corrected[start_frame][:2].copy()
    for qpos in corrected:
        qpos[:2] -= origin_xy

    # 全フレームのルート姿勢をワールドZ軸まわりに回転
    for qpos in corrected:
        r_current = R.from_quat(qpos[3:7][[1, 2, 3, 0]])
        r_new = r_offset * r_current
        qpos[3:7] = r_new.as_quat()[[3, 0, 1, 2]]

    return corrected, origin_xy


def save_motion(qpos_list, start_frame, end_frame, fps, output_path):
    """選択範囲をGMR形式のモーションPKLとして保存する。"""
    selected = qpos_list[start_frame:end_frame + 1]

    root_pos = np.array([q[:3] for q in selected])
    # GMRのqposはwxyz、保存するroot_rotはxyzw
    root_rot = np.array([q[3:7][[1, 2, 3, 0]] for q in selected])
    dof_pos = np.array([q[7:] for q in selected])

    motion_data = {
        "fps": fps,
        "root_pos": root_pos,
        "root_rot": root_rot,
        "dof_pos": dof_pos,
        "local_body_pos": None,
        "link_body_list": None,
    }

    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "wb") as f:
        pickle.dump(motion_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[保存完了] {output_path}")
    print(f"  Frames: {len(selected)}")
    print(f"  FPS: {fps}")
    print(f"  Root XY: ({root_pos[0, 0]:.6f}, {root_pos[0, 1]:.6f})")


def main():
    parser = argparse.ArgumentParser(
        description="GMR G1 Interactive Trimmer / Origin and Yaw Correction"
    )
    parser.add_argument("--smplx_file", type=str, required=True)
    parser.add_argument("--robot", type=str, default="unitree_g1")
    parser.add_argument("--save_path", type=str, default=None)
    parser.add_argument("--manual_deg", type=float, default=None)
    parser.add_argument("--record_video", action="store_true")
    args = parser.parse_args()

    here = pathlib.Path(__file__).parent
    smplx_folder = here / ".." / "assets" / "body_models"

    # 1. SMPL-X読み込み
    print("[1/4] Loading SMPL-X...")
    smplx_data, body_model, smplx_output, actual_human_height = (
        load_smplx_file(args.smplx_file, smplx_folder)
    )

    smplx_data_frames, aligned_fps = get_smplx_data_offline_fast(
        smplx_data, body_model, smplx_output, tgt_fps=30
    )

    if len(smplx_data_frames) == 0:
        raise RuntimeError("SMPL-Xモーションにフレームがありません。")

    # 2. GMRで全フレームをリターゲティング
    print("[2/4] Retargeting to robot...")
    retarget = GMR(
        actual_human_height=actual_human_height,
        src_human="smplx",
        tgt_robot=args.robot,
    )

    all_qpos = []
    for i, frame in enumerate(smplx_data_frames):
        qpos = np.asarray(retarget.retarget(frame)).copy()
        if qpos.ndim != 1 or len(qpos) < 7:
            raise RuntimeError(f"Invalid qpos at frame {i}: {qpos.shape}")
        all_qpos.append(qpos)

        if (i + 1) % 100 == 0 or i == len(smplx_data_frames) - 1:
            print(f"\rRetargeting: {i + 1}/{len(smplx_data_frames)}", end="")

    print("\n[完了] Retargeting finished.")

    total_frames = len(all_qpos)
    start_frame = 0
    end_frame = total_frames - 1
    current_frame = 0
    paused = True
    finished = False

    # 初期補正
    yaw_offset = calculate_yaw_offset(
        all_qpos, start_frame, end_frame, args.manual_deg
    )
    corrected, origin_xy = correct_motion(
        all_qpos, start_frame, end_frame, yaw_offset
    )

    # 3. GMR Viewer初期化
    viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=aligned_fps,
        transparent_robot=0,
        record_video=args.record_video,
        video_path=f"videos/{args.robot}_interactive_corrected.mp4",
    )

    # Windowsのコンソールでも描画を止めずに入力を受け付ける
    command_queue = queue.Queue()

    def input_worker():
        while True:
            try:
                line = input("\nCommand > ").strip()
                command_queue.put(line)
                if line.lower() == "q":
                    return
            except (EOFError, KeyboardInterrupt):
                command_queue.put("q")
                return

    threading.Thread(target=input_worker, daemon=True).start()

    print("\n" + "=" * 58)
    print("GMR INTERACTIVE G1 TRIMMER / ROOT CORRECTION")
    print("=" * 58)
    print("Enter       : 再生 / 一時停止")
    print("[           : 現在フレームをトリミング開始位置に設定")
    print("]           : 現在フレームをトリミング終了位置に設定")
    print("数字        : 指定フレームへ移動して一時停止")
    print("r           : 自動Yaw補正を再計算")
    print("r 45        : Z軸回転補正量を+45度に設定")
    print("s           : トリミング範囲をPKL保存")
    print("q           : 保存せず終了")
    print("=" * 58)

    frame_delay = 1.0 / aligned_fps
    last_time = time.perf_counter()

    try:
        while not finished:
            # コマンド処理
            while not command_queue.empty():
                cmd = command_queue.get()

                if cmd == "":
                    paused = not paused
                    last_time = time.perf_counter()

                elif cmd == "[":
                    start_frame = current_frame
                    print(f"[Trim] Start = {start_frame}")

                    if start_frame > end_frame:
                        end_frame = start_frame

                    yaw_offset = calculate_yaw_offset(
                        all_qpos, start_frame, end_frame
                    )
                    corrected, origin_xy = correct_motion(
                        all_qpos, start_frame, end_frame, yaw_offset
                    )
                    paused = True

                elif cmd == "]":
                    end_frame = current_frame
                    print(f"[Trim] End = {end_frame}")

                    if end_frame < start_frame:
                        start_frame = end_frame

                    yaw_offset = calculate_yaw_offset(
                        all_qpos, start_frame, end_frame
                    )
                    corrected, origin_xy = correct_motion(
                        all_qpos, start_frame, end_frame, yaw_offset
                    )
                    paused = True

                elif cmd.lower() == "r":
                    yaw_offset = calculate_yaw_offset(
                        all_qpos, start_frame, end_frame
                    )
                    corrected, origin_xy = correct_motion(
                        all_qpos, start_frame, end_frame, yaw_offset
                    )
                    print(
                        f"[Auto Yaw] {np.degrees(yaw_offset):.2f}°"
                    )
                    paused = True

                elif cmd.lower().startswith("r "):
                    try:
                        manual_deg = float(cmd.split(maxsplit=1)[1])
                        yaw_offset = np.radians(manual_deg)
                        corrected, origin_xy = correct_motion(
                            all_qpos, start_frame, end_frame, yaw_offset
                        )
                        print(f"[Manual Yaw] {manual_deg:.2f}°")
                        paused = True
                    except ValueError:
                        print("[Error] 例: r 45")

                elif cmd.lower() == "s":
                    output_path = args.save_path
                    if output_path is None:
                        stem = pathlib.Path(args.smplx_file).stem
                        output_path = f"{args.robot}_{stem}_corrected.pkl"

                    save_motion(
                        corrected, start_frame, end_frame,
                        aligned_fps, output_path
                    )
                    finished = True
                    break

                elif cmd.lower() == "q":
                    print("[終了] 保存せずに終了します。")
                    finished = True
                    break

                elif cmd.isdigit():
                    target = int(cmd)
                    if 0 <= target < total_frames:
                        current_frame = target
                        paused = True
                        print(f"[Jump] Frame {current_frame}")
                    else:
                        print(f"[Error] Frameは0～{total_frames - 1}です。")

                else:
                    print("[Error] コマンドを認識できません。")

            if finished:
                break

            # 再生制御
            now = time.perf_counter()
            if not paused and now - last_time >= frame_delay:
                current_frame += 1
                if current_frame > end_frame:
                    current_frame = start_frame
                last_time = now

            # Viewer描画。補正済みG1のみ表示する
            q = corrected[current_frame]
            viewer.step(
                root_pos=q[:3],
                root_rot=q[3:7],
                dof_pos=q[7:],
                human_motion_data=None,
                human_pos_offset=np.zeros(3),
                show_human_body_name=False,
                rate_limit=False,
                follow_camera=False,
            )

            if hasattr(viewer, "viewer") and viewer.viewer is not None:
                viewer.viewer.custom_text = (
                    f"G1 CORRECTED | Frame: {current_frame}/{total_frames - 1}\n"
                    f"Trim: [{start_frame} -> {end_frame}]\n"
                    f"Status: {'PAUSED' if paused else 'PLAYING'}\n"
                    f"Yaw Offset: {np.degrees(yaw_offset):.2f} deg\n"
                    f"Origin XY: ({origin_xy[0]:.3f}, {origin_xy[1]:.3f})"
                )

            time.sleep(0.001)

    finally:
        viewer.close()


if __name__ == "__main__":
    main()
```