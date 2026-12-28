import argparse
import copy
import os
import pickle
import queue
import threading

import numpy as np
from scipy.spatial.transform import Rotation

from general_motion_retargeting import RobotMotionViewer


def wrap_degrees(deg):
    return (deg + 180.0) % 360.0 - 180.0


def calculate_auto_yaw(root_rot, target_yaw_deg=0.0, auto_frames=30):
    # GMR の保存済み root_rot は xyzw 形式
    rotations = Rotation.from_quat(root_rot[:auto_frames])
    yaw = rotations.as_euler("xyz", degrees=False)[:, 2]

    # 角度の境界をまたぐ場合も考慮して円平均を計算
    mean_yaw = np.arctan2(np.mean(np.sin(yaw)), np.mean(np.cos(yaw)))
    target_yaw = np.deg2rad(target_yaw_deg)
    offset = wrap_degrees(np.rad2deg(target_yaw - mean_yaw))

    return float(offset), float(np.rad2deg(mean_yaw))


def correct_motion(root_pos, root_rot, correction_deg):
    corrected_pos = root_pos.copy()
    corrected_rot = root_rot.copy()

    angle = np.deg2rad(correction_deg)
    c, s = np.cos(angle), np.sin(angle)
    rot2d = np.array([
        [c, -s],
        [s,  c],
    ])

    # ルート位置を XY 平面で回転
    rotated_xy = root_pos[:, :2] @ rot2d.T

    # 回転後の先頭フレームを XY 原点に合わせる
    corrected_pos[:, :2] = rotated_xy - rotated_xy[0]

    # Z 高さは変更しない
    corrected_pos[:, 2] = root_pos[:, 2]

    # 位置と同じ yaw 補正をルート姿勢にも適用
    yaw_rotation = Rotation.from_euler("z", angle)
    original_rotations = Rotation.from_quat(root_rot)

    corrected_rot = np.array([
        (yaw_rotation * rotation).as_quat()
        for rotation in original_rotations
    ])

    return corrected_pos, corrected_rot

def apply_z_offset(root_pos, z_offset):
    corrected_pos = root_pos.copy()
    corrected_pos[:, 2] = root_pos[:, 2] + z_offset
    return corrected_pos
    
def save_motion(data, root_pos, root_rot, save_path):
    output = copy.deepcopy(data)
    output["root_pos"] = root_pos.copy()
    output["root_rot"] = root_rot.copy()

    save_dir = os.path.dirname(os.path.abspath(save_path))
    os.makedirs(save_dir, exist_ok=True)

    with open(save_path, "wb") as f:
        pickle.dump(output, f)

    print(f"[SAVE] {save_path}")


def input_worker(commands):
    while True:
        try:
            line = input(
                "\n[Enter=再生/一時停止, m=手動角度, "
                "z=Zオフセット, r=自動補正, s=保存, q=終了] > "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            commands.put(("cmd", "q"))
            return

        if line.lower() == "m":
            try:
                angle = float(input("補正角度（度）> ").strip())
                commands.put(("manual", angle))
            except ValueError:
                print("[ERROR] 数値を入力してください。")
            except (EOFError, KeyboardInterrupt):
                commands.put(("cmd", "q"))
                return
        elif line.lower().startswith("m "):
            try:
                commands.put(("manual", float(line.split(maxsplit=1)[1])))
            except ValueError:
                print("[ERROR] 例: m 45")
        elif line.lower() == "z":
            try:
                offset = float(input("Zオフセット（メートル）> ").strip())
                commands.put(("z_offset", offset))
            except ValueError:
                print("[ERROR] 数値を入力してください。")
            except (EOFError, KeyboardInterrupt):
                commands.put(("cmd", "q"))
                return
        elif line.lower().startswith("z "):
            try:
                commands.put(("z_offset", float(line.split(maxsplit=1)[1])))
            except ValueError:
                print("[ERROR] 例: z 0.1 または z -0.2")
        else:
            commands.put(("cmd", line.lower()))



def main():
    parser = argparse.ArgumentParser(
        description="GMR の既存 G1 PKL を原点・yaw 補正して Viewer で確認"
    )
    parser.add_argument(
        "--robot",
        type=str,
        default="unitree_g1",
        help="GMR のロボット名",
    )
    parser.add_argument(
        "--robot_motion_path",
        type=str,
        required=True,
        help="入力する既存の G1 .pkl",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default=None,
        help="補正結果の保存先。省略時は入力ファイル名に _corrected.pkl を付加",
    )
    parser.add_argument(
        "--auto_frames",
        type=int,
        default=30,
        help="自動補正の平均 yaw を計算する先頭フレーム数",
    )
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument(
        "--video_path",
        type=str,
        default="videos/corrected_preview.mp4",
    )
    args = parser.parse_args()

    input_path = os.path.abspath(args.robot_motion_path)
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"PKL が見つかりません: {input_path}")

    with open(input_path, "rb") as f:
        motion_data = pickle.load(f)

    required_keys = ("fps", "root_pos", "root_rot", "dof_pos")
    missing = [key for key in required_keys if key not in motion_data]
    if missing:
        raise KeyError(f"PKL に必要なキーがありません: {missing}")

    root_pos = np.asarray(motion_data["root_pos"], dtype=np.float64)
    root_rot = np.asarray(motion_data["root_rot"], dtype=np.float64)
    dof_pos = np.asarray(motion_data["dof_pos"], dtype=np.float64)
    fps = float(motion_data["fps"])

    if root_pos.ndim != 2 or root_pos.shape[1] != 3:
        raise ValueError(f"root_pos の形状が不正です: {root_pos.shape}")
    if root_rot.shape != (len(root_pos), 4):
        raise ValueError(f"root_rot の形状が不正です: {root_rot.shape}")
    if dof_pos.ndim != 2 or len(dof_pos) != len(root_pos):
        raise ValueError(f"dof_pos の形状が不正です: {dof_pos.shape}")
    if len(root_pos) == 0:
        raise ValueError("PKL にフレームがありません。")
    if not np.all(np.isfinite(root_rot)):
        raise ValueError("root_rot に NaN または無限大があります。")

    auto_frames = max(1, min(args.auto_frames, len(root_rot)))
    auto_offset, mean_yaw = calculate_auto_yaw(root_rot,auto_frames=auto_frames,)


    print(f"\n[INPUT] {input_path}")
    print(f"[INFO] Frames={len(root_pos)}, FPS={fps:g}, DOF={dof_pos.shape[1]}")
    print(f"[AUTO] 対象フレーム数: {auto_frames}")
    print(f"[AUTO] 補正前の平均 yaw: {mean_yaw:.2f} deg")
    print(f"[AUTO] 適用する補正角度: {auto_offset:.2f} deg")
    print("[INFO] まず自動補正の結果を Viewer で確認してください。")

    if args.save_path:
        save_path = os.path.abspath(args.save_path)
    else:
        stem, ext = os.path.splitext(input_path)
        save_path = stem + "_corrected.pkl"

    if args.record_video:
        video_dir = os.path.dirname(os.path.abspath(args.video_path))
        os.makedirs(video_dir, exist_ok=True)

    current_offset = auto_offset
    default_z_offset = 0.0
    current_z_offset = default_z_offset
    corrected_pos, corrected_rot = correct_motion(
        root_pos, root_rot, current_offset
    )
    corrected_pos = apply_z_offset(corrected_pos, current_z_offset)

    viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=fps,
        camera_follow=False,
        record_video=args.record_video,
        video_path=args.video_path,
    )

    commands = queue.Queue()
    threading.Thread(
        target=input_worker,
        args=(commands,),
        daemon=True,
    ).start()

    frame_idx = 0
    paused = False
    running = True

    try:
        while running:
            # Viewer の描画ループ内でコマンドを反映する
            while True:
                try:
                    command, value = commands.get_nowait()
                except queue.Empty:
                    break

                if command == "cmd":
                    if value == "":
                        paused = not paused
                        print("[PAUSE]" if paused else "[PLAY]")
                    elif value == "r":
                        current_offset = auto_offset
                        current_z_offset = default_z_offset
                        corrected_pos, corrected_rot = correct_motion(
                            root_pos, root_rot, current_offset
                        )
                        corrected_pos = apply_z_offset(corrected_pos, current_z_offset)
                        frame_idx = 0
                        paused = False
                        print(
                            f"[AUTO] yaw={current_offset:.2f} deg, "
                            f"Z={current_z_offset:.3f} m で先頭から再確認します。"
                        )
                    elif value == "s":
                        save_motion(
                            motion_data,
                            corrected_pos,
                            corrected_rot,
                            save_path,
                        )
                        running = False
                        break
                    elif value == "q":
                        running = False
                        break
                    elif value:
                        print("[INFO] m / r / s / q または Enter を使用してください。")

                elif command == "manual":
                    current_offset = wrap_degrees(value)
                    corrected_pos, corrected_rot = correct_motion(
                        root_pos, root_rot, current_offset
                    )
                    corrected_pos = apply_z_offset(corrected_pos, current_z_offset)
                    frame_idx = 0
                    paused = False
                    print(
                        f"[MANUAL] yaw={current_offset:.2f} deg, "
                        f"Z={current_z_offset:.3f} m で先頭から再確認します。"
                    )

                elif command == "z_offset":
                    current_z_offset = value
                    corrected_pos, corrected_rot = correct_motion(
                        root_pos, root_rot, current_offset
                    )
                    corrected_pos = apply_z_offset(corrected_pos, current_z_offset)
                    frame_idx = 0
                    paused = False
                    print(
                        f"[Z OFFSET] {current_z_offset:+.3f} m "
                        "で先頭から再確認します。"
                    )

            if not running:
                break
                
            viewer_root_rot_wxyz = corrected_rot[frame_idx][[3, 0, 1, 2]]

            viewer.step(
                root_pos=corrected_pos[frame_idx],
                root_rot=viewer_root_rot_wxyz,
                dof_pos=dof_pos[frame_idx],
                rate_limit=True,
                follow_camera=False,
            )

            if not paused:
                frame_idx = (frame_idx + 1) % len(root_pos)

    finally:
        viewer.close()


if __name__ == "__main__":
    main()
