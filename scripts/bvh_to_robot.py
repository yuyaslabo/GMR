import argparse
import pathlib
import time
import os
import pickle
import copy
import sys
import numpy as np
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.lafan1 import load_bvh_file
from rich import print
from tqdm import tqdm

if os.name == "nt":
    import msvcrt
else:
    import select

def read_command():
    if os.name == "nt":
        if not hasattr(read_command, "buffer"):
            read_command.buffer = ""
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                cmd = read_command.buffer.lower()
                read_command.buffer = ""
                print()
                return cmd
            elif ch == "\b":
                read_command.buffer = read_command.buffer[:-1]
            elif ch in ("\x00", "\xe0"):
                msvcrt.getwch()
            else:
                read_command.buffer += ch
        return None
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    return sys.stdin.readline().strip().lower() if ready else None

if __name__ == "__main__":
    HERE = pathlib.Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--bvh_file", help="BVH motion file to load.", required=True, type=str)
    parser.add_argument("--format", choices=["lafan1", "nokov"], default="lafan1")
    parser.add_argument("--loop", default=False, action="store_true", help="Loop the motion.")
    parser.add_argument("--robot", choices=["g1_vam", "unitree_g1", "unitree_g1_with_hands", "booster_t1", "stanford_toddy", "fourier_n1", "engineai_pm01", "pal_talos"], default="unitree_g1")
    parser.add_argument("--record_video", action="store_true", default=False)
    parser.add_argument("--video_path", type=str, default="videos/example.mp4")
    parser.add_argument("--rate_limit", action="store_true", default=False)
    parser.add_argument("--save_path", default=None, help="Path to save the trimmed robot motion.")
    parser.add_argument("--motion_fps", default=30, type=int)
    args = parser.parse_args()

    if args.save_path is not None:
        save_dir = os.path.dirname(args.save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

    bvh_frames, actual_human_height = load_bvh_file(args.bvh_file, format=args.format)
    if len(bvh_frames) == 0:
        raise ValueError("BVH contains no motion frames.")

    retargeter = GMR(src_human=f"bvh_{args.format}", tgt_robot=args.robot, actual_human_height=actual_human_height)
    motion_fps = args.motion_fps
    viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=motion_fps,
        transparent_robot=0,
        record_video=args.record_video,
        video_path=args.video_path,
    )

    qpos_list = []
    human_data_list = []
    for human_frame in tqdm(bvh_frames, desc="Retargeting"):
        qpos = retargeter.retarget(human_frame)
        qpos_list.append(np.asarray(qpos).copy())
        human_data_list.append(copy.deepcopy(retargeter.scaled_human_data))

    total_frames = len(qpos_list)
    start_frame = 0
    end_frame = total_frames - 1
    current_frame = 0
    playing = False
    previewing = False
    confirming = False
    save_and_exit = False
    exit_requested = False
    preview_frame = 0
    last_time = time.time()
    frame_delay = 1.0 / motion_fps

    print("\n" + "=" * 50)
    print(" GMR INTERACTIVE TRIMMER MODE")
    print("=" * 50)
    print(" Enter      : 再生 / 一時停止")
    print(" [          : 現在フレームを開始位置に設定")
    print(" ]          : 現在フレームを終了位置に設定")
    print(" 数字 + Enter: 指定フレームへ移動して一時停止")
    print(" s + Enter  : トリミング範囲をループ試験再生")
    print(" 試験再生中・終了後 y + Enter: 保存して終了")
    print(" 試験再生中・終了後 n + Enter: トリミング画面に戻る")
    print(" q + Enter  : 保存せず終了")
    print("=" * 50)
    print("コンソールにコマンドを入力してください。")

    if hasattr(viewer, "viewer") and viewer.viewer is not None:
        viewer.viewer._key_callback = None

    try:
        while not exit_requested:
            cmd = read_command()

            if cmd is not None:
                if confirming or previewing:
                    if cmd == "y":
                        save_and_exit = True
                        exit_requested = True
                    elif cmd == "n":
                        confirming = False
                        previewing = False
                        current_frame = start_frame
                        playing = False
                        print("トリミング画面に戻りました。")
                elif cmd == "":
                    playing = not playing
                elif cmd == "[":
                    start_frame = current_frame
                    if start_frame > end_frame:
                        end_frame = start_frame
                    print(f"開始フレーム: {start_frame}")
                elif cmd == "]":
                    end_frame = current_frame
                    if end_frame < start_frame:
                        start_frame = end_frame
                    print(f"終了フレーム: {end_frame}")
                elif cmd.isdigit():
                    target_frame = int(cmd)
                    if target_frame < total_frames:
                        current_frame = target_frame
                        playing = False
                        print(f"フレーム移動: {current_frame}")
                    else:
                        print(f"フレーム番号が範囲外です (0-{total_frames - 1})")
                elif cmd == "s":
                    if start_frame >= end_frame:
                        print("開始位置は終了位置より前に設定してください。")
                    else:
                        preview_frame = start_frame
                        previewing = True
                        confirming = False
                        playing = True
                        last_time = time.time()
                        print(f"試験再生: {start_frame} -> {end_frame}")
                        print("試験再生中でも、y + Enter で保存、n + Enter で編集に戻ります。")
                elif cmd == "q":
                    exit_requested = True

            if exit_requested:
                break

            now = time.time()
            if previewing:
                if now - last_time >= frame_delay:
                    preview_frame += 1
                    last_time = now
                    if preview_frame > end_frame:
                        preview_frame = start_frame
                        previewing = False
                        confirming = True
                        playing = False
                        print("\n試験再生終了。y + Enter: 保存 / n + Enter: 編集に戻る")
            elif playing and now - last_time >= frame_delay:
                current_frame += 1
                last_time = now
                if current_frame >= total_frames:
                    current_frame = 0 if args.loop else total_frames - 1
                    if not args.loop:
                        playing = False

            display_frame = preview_frame if previewing else current_frame
            qpos = qpos_list[display_frame]
            status_str = "CONFIRM" if confirming else "PREVIEW" if previewing else "PAUSED" if not playing else "PLAYING"

            sys.stdout.write(
                f"\r▶️ FRAME: {display_frame:04d}/{total_frames-1:04d} | "
                f"🎯 RANGE: [{start_frame:04d} -> {end_frame:04d}] | "
                f"STATUS: {status_str} | Command: "
            )
            sys.stdout.flush()
            viewer.step(
                root_pos=qpos[:3],
                root_rot=qpos[3:7],
                dof_pos=qpos[7:],
                human_motion_data=human_data_list[display_frame],
                rate_limit=False,
                follow_camera=True,
            )
            if not playing and not previewing:
                time.sleep(0.001)

    finally:
        viewer.close()

    if save_and_exit:
        trimmed_qpos = qpos_list[start_frame:end_frame + 1]
        root_pos = np.array([q[:3] for q in trimmed_qpos])
        root_rot = np.array([q[3:7][[1, 2, 3, 0]] for q in trimmed_qpos])
        dof_pos = np.array([q[7:] for q in trimmed_qpos])
        motion_data = {
            "fps": motion_fps,
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
            "local_body_pos": None,
            "link_body_list": None,
        }

        if args.save_path is None:
            print("保存先が指定されていないため、ファイルは保存されません。--save_path を指定してください。")
        else:
            with open(args.save_path, "wb") as f:
                pickle.dump(motion_data, f)
            print(f"{len(trimmed_qpos)} フレームを保存しました: {args.save_path}")
    else:
        print("保存せずに終了しました。")