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
        choices=["unitree_g1", "unitree_g1_with_hands", "unitree_h1", "unitree_h1_2",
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

    manager = TrimmingManager(total_buffered_frames)
    
    print("\n" + "="*50)
    print(" 🎬 GMR INTERACTIVE TRIMMER MODE (CONSOLE CONTROL)")
    print("="*50)
    print("  ⚠️ 【このターミナル（コンソール）画面】で文字を入力してEnterを押してください。")
    print("--------------------------------------------------")
    print(" [ 何も入れずにEnter ] : 再生 / 一時停止 (トグル切り替え)")
    print(" [         [         ] : 現在のフレームを開始位置 (Start) に設定")
    print(" [         ]         ] : 現在のフレームを終了位置 (End) に設定")
    print(" [    (数字を入力)    ] : 指定したフレーム番号へジャンプして一時停止")
    print(" [         s         ] : トリミングを確定して最終保存 (.pkl & .npz)")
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
                # Enterが押されたら入力を取得
                cmd = sys.stdin.readline().strip()
                
                if cmd == "":
                    # 何も入力せずEnterなら 再生/一時停止 の切り替え
                    manager.is_paused = not manager.is_paused
                elif cmd == "[":
                    manager.start_frame = manager.trim_idx
                elif cmd == "]":
                    manager.end_frame = manager.trim_idx
                elif cmd.lower() == "s":
                    if manager.start_frame >= manager.end_frame:
                        # 画面上の1行表示を崩さないよう改行を入れて警告
                        print("\n❌ Error: Start frame must be less than end frame! Adjust bounds.")
                    else:
                        manager.trimming_done = True
                elif cmd.isdigit():
                    # 数値が入力された場合はそのフレームへジャンプして一時停止
                    target_idx = int(cmd)
                    if 0 <= target_idx < total_buffered_frames:
                        manager.trim_idx = target_idx
                        manager.is_paused = True  # ジャンプ後は確認しやすいよう一時停止

        except Exception as e:
            pass

        # 2. 時間経過によるフレーム進行管理
        current_time = time.time()
        if not manager.is_paused:
            if current_time - last_time >= frame_delay:
                manager.trim_idx += 1
                if manager.trim_idx >= total_buffered_frames:
                    manager.trim_idx = 0  # 自動ループ再生
                last_time = current_time
        else:
            last_time = current_time

        # 3. コンソール上でのリアルタイム1行上書き表示
        # \r で行頭に戻り、end="" で改行を防ぐことで、ログを流さずにフレーム数を更新し続けます
        status_str = "PAUSED" if manager.is_paused else "PLAYING"
        sys.stdout.write(
            f"\r▶️ FRAME: {manager.trim_idx:04d}/{total_buffered_frames-1:04d} | "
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
        qpos_curr = all_qpos_list[manager.trim_idx]
        robot_motion_viewer.step(
            root_pos=qpos_curr[:3],
            root_rot=qpos_curr[3:7],
            dof_pos=qpos_curr[7:],
            human_motion_data=all_human_data_list[manager.trim_idx],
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
    print(f"\n✂️ Applying trim: slicing frames {manager.start_frame} to {manager.end_frame}...")
    
    # 計算済みバッファから選択範囲を切り出す
    qpos_list = all_qpos_list[manager.start_frame:manager.end_frame + 1]

    if args.save_path is not None:
        import pickle
        root_pos = np.array([qpos[:3] for qpos in qpos_list])
        # save from wxyz to xyzw
        root_rot = np.array([qpos[3:7][[1,2,3,0]] for qpos in qpos_list])
        dof_pos = np.array([qpos[7:] for qpos in qpos_list])
        local_body_pos = None
        body_names = None
        
        motion_data = {
            "fps": aligned_fps,
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
            "local_body_pos": local_body_pos,
            "link_body_list": body_names,
        }
        with open(args.save_path, "wb") as f:
            pickle.dump(motion_data, f)
        print(f"✨ Saved trimmed robot motion to {args.save_path}")

    # # --- [オプション] オリジナルの SMPL-X (.npz) も同時にトリミングして別名保存 ---
    # try:
        # raw_npz_data = np.load(args.smplx_file, allow_pickle=True)
        # orig_dict = {k: raw_npz_data[k] for k in raw_npz_data.files}
        # base_len = orig_dict['poses'].shape[0] if 'poses' in orig_dict else total_buffered_frames
        # ratio = base_len / total_buffered_frames
        
        # orig_start = int(manager.start_frame * ratio)
        # orig_end = int(manager.end_frame * ratio)
        
        # trimmed_npz_dict = {}
        # for k, v in orig_dict.items():
            # if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == base_len:
                # trimmed_npz_dict[k] = v[orig_start:orig_end + 1]
            # else:
                # trimmed_npz_dict[k] = v
        
        # npz_out_path = args.smplx_file.replace(".npz", "_trimmed.npz")
        # np.savez(npz_out_path, **trimmed_npz_dict)
        # print(f"✨ Original SMPL-X data also saved to: {npz_out_path}")
    # except Exception as e:
        # print(f"⚠️ SMPL-X .npz のトリミング保存をスキップ: {e}")

    robot_motion_viewer.close()