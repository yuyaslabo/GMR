import argparse
import pathlib
import os
import time

import numpy as np

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.smpl import load_smplx_file, get_smplx_data_offline_fast

from rich import print

if __name__ == "__main__":
    
    HERE = pathlib.Path(__file__).parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smplx_file",
        help="SMPLX motion file to load.",
        type=str,
        # required=True,
        default="/home/yanjieze/projects/g1_wbc/GMR/motion_data/ACCAD/Male1General_c3d/General_A1_-_Stand_stageii.npz",
        # default="/home/yanjieze/projects/g1_wbc/GMR/motion_data/ACCAD/Male2MartialArtsKicks_c3d/G8_-__roundhouse_left_stageii.npz"
        # default="/home/yanjieze/projects/g1_wbc/TWIST-dev/motion_data/AMASS/KIT_572_dance_chacha11_stageii.npz"
        # default="/home/yanjieze/projects/g1_wbc/GMR/motion_data/ACCAD/Male2MartialArtsPunches_c3d/E1_-__Jab_left_stageii.npz",
        # default="/home/yanjieze/projects/g1_wbc/GMR/motion_data/ACCAD/Male1Running_c3d/Run_C24_-_quick_side_step_left_stageii.npz",
    )
    
    parser.add_argument(
        "--robot",
        choices=["g1_vam", "unitree_g1", "unitree_g1_with_hands", "unitree_h1", "unitree_h1_2",
                 "booster_t1", "booster_t1_29dof","stanford_toddy", "fourier_n1", 
                "engineai_pm01", "kuavo_s45", "hightorque_hi", "galaxea_r1pro", "berkeley_humanoid_lite", "booster_k1",
                "pnd_adam_lite", "openloong", "tienkung", "fourier_gr3","mimickit_humanoid"],
        default="unitree_g1",
    )
    
    parser.add_argument(
        "--save_path",
        default=None,
        help="Path to save the robot motion.",
    )
    
    parser.add_argument(
        "--loop",
        default=False,
        action="store_true",
        help="Loop the motion.",
    )

    parser.add_argument(
        "--record_video",
        default=False,
        action="store_true",
        help="Record the video.",
    )

    parser.add_argument(
        "--rate_limit",
        default=False,
        action="store_true",
        help="Limit the rate of the retargeted robot motion to keep the same as the human motion.",
    )

    args = parser.parse_args()


    SMPLX_FOLDER = HERE / ".." / "assets" / "body_models"
    
    
    # Load SMPLX trajectory
    smplx_data, body_model, smplx_output, actual_human_height = load_smplx_file(
        args.smplx_file, SMPLX_FOLDER
    )
    
    # align fps
    tgt_fps = 30
    smplx_data_frames, aligned_fps = get_smplx_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=tgt_fps)
    
   
    # Initialize the retargeting system
    retarget = GMR(
        actual_human_height=actual_human_height,
        src_human="smplx",
        tgt_robot=args.robot,
    )
    
    robot_motion_viewer = RobotMotionViewer(robot_type=args.robot,
                                            motion_fps=aligned_fps,
                                            transparent_robot=0,
                                            record_video=args.record_video,
                                            video_path=f"videos/{args.robot}_{args.smplx_file.split('/')[-1].split('.')[0]}.mp4",)
    

    curr_frame = 0
    # FPS measurement variables
    fps_counter = 0
    fps_start_time = time.time()
    fps_display_interval = 2.0  # Display FPS every 2 seconds
    
    if args.save_path is not None:
        save_dir = os.path.dirname(args.save_path)
        if save_dir:  # Only create directory if it's not empty
            os.makedirs(save_dir, exist_ok=True)
        qpos_list = []
    
    # Start the viewer
    # =========================================================================
    # 🔄 [オリジナル機能ベース] 1. 全フレームのリターゲティング計算 & 一次保存
    # =========================================================================
    print("\n▶️ Running original retargeting pipeline to buffer full motion...")
    
    all_qpos_list = []      # 全フレームの計算済みqposを一時保存するバッファ
    all_human_data_list = [] # 全フレームの人間のモーションデータを保持するバッファ
    
    i = -1
    while True:
        if args.loop:
            i = (i + 1) % len(smplx_data_frames)
        else:
            i += 1
            if i >= len(smplx_data_frames):
                break
        
        # FPS measurement
        fps_counter += 1
        current_time = time.time()
        if current_time - fps_start_time >= fps_display_interval:
            actual_fps = fps_counter / (current_time - fps_start_time)
            print(f"Actual rendering FPS: {actual_fps:.2f}")
            fps_counter = 0
            fps_start_time = current_time
        
        # Update task targets.
        smplx_data = smplx_data_frames[i]

        # retarget
        qpos = retarget.retarget(smplx_data)
        all_qpos_list.append(qpos)
        all_human_data_list.append(retarget.scaled_human_data)

        # visualize (オリジナルそのまま)
        robot_motion_viewer.step(
            root_pos=qpos[:3],
            root_rot=qpos[3:7],
            dof_pos=qpos[7:],
            human_motion_data=retarget.scaled_human_data,
            human_pos_offset=np.array([0.0, 0.0, 0.0]),
            show_human_body_name=False,
            rate_limit=args.rate_limit,
            follow_camera=False,
        )

    # =========================================================================
    # 🎬 [新規追加] 2. リターゲティングデータを用いたインタラクティブ・トリミング
    # =========================================================================
    total_buffered_frames = len(all_qpos_list)

    # nonlocalエラーを回避するため、状態管理用のクラスを定義
    class TrimmingManager:
        def __init__(self, max_frames):
            self.start_frame = 0
            self.end_frame = max_frames - 1
            self.is_paused = False
            self.trimming_done = False
            self.trim_idx = 0
            self.max_frames = max_frames
            self.previewing = False
            self.confirming = False
            self.preview_idx = 0
            self.save_and_exit = False

    manager = TrimmingManager(total_buffered_frames)
    
    print("\n" + "="*50)
    print(" 🎬 GMR INTERACTIVE TRIMMER MODE")
    print("="*50)
    print(" [  Enter  ] : 再生 / 一時停止")
    print(" [    [    ] : 現在のフレームを開始位置に設定")
    print(" [    ]    ] : 現在のフレームを終了位置に設定")
    print(" [   数字  ] : 指定フレームへジャンプして一時停止")
    print(" [    s    ] : トリミング範囲を確定して試験再生")
    print(" [    q    ] : 保存せずに終了")
    print("--------------------------------------------------")
    print(" 試験再生終了後:")
    print(" [    y    ] : この範囲で保存して終了")
    print(" [    n    ] : トリミング画面に戻る")
    print("="*50)

    # 既存のMuJoCoコールバックはクリア
    if hasattr(robot_motion_viewer, 'viewer') and robot_motion_viewer.viewer is not None:
        robot_motion_viewer.viewer._key_callback = None

    import sys
    import select

    last_time = time.time()
    frame_delay = 1.0 / aligned_fps

    while not manager.trimming_done:
        # 1. コンソール入力の監視 (タイムアウトを極小にして描画ループを止めないようにする)
        # Windows/Linux両対応のため select を try-except で囲んでいます
        try:
            rlist, _, _ = select.select([sys.stdin], [], [], 0.001)
            if rlist:
                cmd = sys.stdin.readline().strip().lower()

                if cmd == "q":
                    manager.save_and_exit = False
                    manager.trimming_done = True
                    print("\n[↩] 保存せずに終了します。")
                elif manager.confirming:
                    if cmd == "y":
                        manager.save_and_exit = True
                        manager.trimming_done = True
                    elif cmd == "n":
                        manager.confirming = False
                        manager.previewing = False
                        manager.trim_idx = manager.start_frame
                        manager.is_paused = True
                        print("\n[↩] トリミング画面に戻りました。範囲を修正してください。")

                elif manager.previewing:
                    pass

                elif cmd == "":
                    manager.is_paused = not manager.is_paused
                elif cmd == "[":
                    manager.start_frame = manager.trim_idx
                elif cmd == "]":
                    manager.end_frame = manager.trim_idx
                elif cmd == "s":
                    if manager.start_frame >= manager.end_frame:
                        print("\n❌ Error: Start frame must be less than end frame!")
                    else:
                        manager.preview_idx = manager.start_frame
                        manager.previewing = True
                        manager.confirming = False
                        manager.is_paused = False
                        last_time = time.time()
                        print(
                            f"\n▶️ トリミング済みモーションを試験再生します: "
                            f"{manager.start_frame} -> {manager.end_frame}"
                        )
                elif cmd.isdigit():
                    target_idx = int(cmd)
                    if 0 <= target_idx < total_buffered_frames:
                        manager.trim_idx = target_idx
                        manager.is_paused = True

        except Exception:
            pass

        # 2. 時間経過によるフレーム進行管理
        current_time = time.time()

        if manager.previewing:
            if current_time - last_time >= frame_delay:
                manager.preview_idx += 1
                last_time = current_time

                # トリミング範囲の末尾に到達したら先頭へ戻る
                if manager.preview_idx > manager.end_frame:
                    manager.preview_idx = manager.start_frame

        elif not manager.is_paused and not manager.confirming:
            if current_time - last_time >= frame_delay:
                manager.trim_idx += 1
                if manager.trim_idx >= total_buffered_frames:
                    manager.trim_idx = 0
                last_time = current_time
        else:
            last_time = current_time

        # 3. コンソール上でのリアルタイム1行上書き表示
        # \r で行頭に戻り、end="" で改行を防ぐことで、ログを流さずにフレーム数を更新し続けます
        if manager.confirming:
            status_str = "CONFIRM"
        elif manager.previewing:
            if cmd == "y":
                manager.save_and_exit = True
                manager.trimming_done = True
            elif cmd == "n":
                manager.previewing = False
                manager.trim_idx = manager.start_frame
                manager.is_paused = True
                print("\n[↩] トリミング画面に戻りました。範囲を修正してください。")
        else:
            status_str = "PAUSED" if manager.is_paused else "PLAYING"

        display_idx = manager.preview_idx if manager.previewing or manager.confirming else manager.trim_idx
        sys.stdout.write(
            f"\r▶️ FRAME: {display_idx:04d}/{total_buffered_frames-1:04d} | "
            f"🎯 RANGE: [{manager.start_frame:04d} -> {manager.end_frame:04d}] | "
            f"STATUS: {status_str} | Command: "
        )
        sys.stdout.flush()

        # 4. MuJoCoウインドウ側のカスタムテキストも同期更新
        if hasattr(robot_motion_viewer, 'viewer') and robot_motion_viewer.viewer is not None:
            robot_motion_viewer.viewer.custom_text = (
                f"TRIM Frame: {manager.trim_idx}/{total_buffered_frames-1}\n"
                f"Selected Range: [{manager.start_frame} -> {manager.end_frame}]\n"
                f"Status: {status_str}\n"
                f"Check Console Terminal to Type Commands"
            )

        # 5. バッファからqposデータを取得してMuJoCo描画
        qpos_curr = all_qpos_list[display_idx]
        robot_motion_viewer.step(
            root_pos=qpos_curr[:3],
            root_rot=qpos_curr[3:7],
            dof_pos=qpos_curr[7:],
            human_motion_data=all_human_data_list[display_idx],
            human_pos_offset=np.array([0.0, 0.0, 0.0]),
            show_human_body_name=False,
            rate_limit=False,  # ループ内の時間制御に任せるためFalse
            follow_camera=False,
        )

    # ループを抜けたら最後に一度改行を入れる
    print("\n[✓] Trimming finished.")
    
    if hasattr(robot_motion_viewer, 'viewer') and robot_motion_viewer.viewer is not None:
        robot_motion_viewer.viewer.custom_text = ""

    # =========================================================================
    # 💾 3. 確定したトリミング範囲でスライスし、オリジナル形式で最終保存
    # =========================================================================
    if manager.save_and_exit:
        print(f"\n✂️ Applying trim: slicing frames {manager.start_frame} to {manager.end_frame}...")

        qpos_list = all_qpos_list[manager.start_frame:manager.end_frame + 1]

        if args.save_path is not None:
            import pickle
            root_pos = np.array([qpos[:3] for qpos in qpos_list])
            root_rot = np.array([qpos[3:7][[1, 2, 3, 0]] for qpos in qpos_list])
            dof_pos = np.array([qpos[7:] for qpos in qpos_list])

            motion_data = {
                "fps": aligned_fps,
                "root_pos": root_pos,
                "root_rot": root_rot,
                "dof_pos": dof_pos,
                "local_body_pos": None,
                "link_body_list": None,
            }

            with open(args.save_path, "wb") as f:
                pickle.dump(motion_data, f)

            print(f"✨ Saved trimmed robot motion to {args.save_path}")
        else:
            print("⚠️ --save_path が指定されていないため、ファイルは保存されません。")
    else:
        print("\n[↩] 保存せずに終了しました。")

    robot_motion_viewer.close()