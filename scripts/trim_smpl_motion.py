import os
import argparse
import pathlib
import numpy as np
import time
import mujoco
import mujoco.viewer

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.smpl import load_smplx_file, get_smplx_data_offline_fast

# 既存の smplx_to_robot.py で使われている GMR の関数をインポート
# ※プロジェクトのインポート構成に合わせて適宜調整してください
from smplx_to_robot import load_smplx_file, get_smplx_data_offline_fast, RobotMotionViewer

def main():
    HERE = pathlib.Path(__file__).parent

    parser = argparse.ArgumentParser(description="SMPL-X Pre-retargeting Trimmer")
    parser.add_argument(
        "--smplx_file",
        help="SMPLX motion file to load.",
        type=str,
        default="/home/yanjieze/projects/g1_wbc/GMR/motion_data/ACCAD/Male1General_c3d/General_A1_-_Stand_stageii.npz",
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
        "--output_file",
        type=str,
        default=None,
        help="Path to save trimmed SMPL-X .npz file. If None, appends '_trimmed.npz'",
    )
    parser.add_argument(
        "--rate_limit",
        default=True, # トリミング時に正確な速度で見れるようデフォルトTrueを推奨
        action="store_true",
        help="Limit the rate of the motion preview.",
    )

    args = parser.parse_args()

    SMPLX_FOLDER = HERE / ".." / "assets" / "body_models"
    
    # 1. 元の npz データをそのまま読み込んで保持（後で丸ごとスライスして保存するため）
    raw_npz_data = np.load(args.smplx_file, allow_pickle=True)
    orig_dict = {k: raw_npz_data[k] for k in raw_npz_data.files}

    # 2. 提示いただいた読み込みロジックを使って SMPL-X データを展開
    smplx_data, body_model, smplx_output, actual_human_height = load_smplx_file(
        args.smplx_file, SMPLX_FOLDER
    )

    # 3. タイムフレーム展開 (tgt_fps=30)
    tgt_fps = 30
    smplx_data_frames, aligned_fps = get_smplx_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=tgt_fps)
    total_frames = len(smplx_data_frames)

    # 4. プレビュー用に Viewer を起動
    # リターゲティング前の確認なのでロボットを透明化（または端に固定）
    robot_motion_viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=aligned_fps,
        transparent_robot=1, # ロボットを透明にして人間（SMPL-X）のみ集中して確認
        record_video=False,
    )

    # トリミング状態の管理用変数
    start_frame = 0
    end_frame = total_frames - 1
    is_paused = False
    save_requested = False
    i = 0

    print("\n" + "="*50)
    print(" 🎬 BEFORE-RETARGET: SMPL-X INTERACTIVE TRIMMING")
    print("="*50)
    print(" [ SPACE ] : 一時停止 / 再生 (ポーズ中にコマ送り可能)")
    print(" [   [   ] : 現在のフレームを開始位置(Start)に設定")
    print(" [   ]   ] : 現在のフレームを終了位置(End)に設定")
    print(" [   S   ] : トリミングした範囲で SMPL-X .npz を保存して終了")
    print(" [ 右矢印] : (一時停止中) 1フレーム進む")
    print(" [ 左矢印] : (一時停止中) 1フレーム戻る")
    print("="*50 + "\n")

    # キーボードイベントハンドラ
    def custom_key_callback(keycode):
        nonlocal is_paused, start_frame, end_frame, save_requested, i
        # 32: SPACE, 91: '[', 93: ']', 83: 'S', 262: RIGHT_ARROW, 263: LEFT_ARROW
        if keycode == 32:
            is_paused = not is_paused
            print(f"--- {'PAUSED' if is_paused else 'RESUMED'} ---")
        elif keycode == 91:
            start_frame = i
            print(f" [✓] Start Frame set to: {start_frame}")
        elif keycode == 93:
            end_frame = i
            print(f" [✓] End Frame set to: {end_frame}")
        elif keycode == 83:
            save_requested = True
        elif keycode == 262 and is_paused:
            i = (i + 1) % total_frames
        elif keycode == 263 and is_paused:
            i = (i - 1) % total_frames

    # RobotMotionViewer の内部ビューワーにコールバックを登録
    if hasattr(robot_motion_viewer, 'viewer') and robot_motion_viewer.viewer is not None:
        robot_motion_viewer.viewer._key_callback = custom_key_callback

    while True:
        # フレームの自動進行管理
        if not is_paused:
            i += 1
            if i >= total_frames:
                i = total_frames - 1
                is_paused = True
                print("--- End of motion reached. Paused for trimming. ---")

        # 画面に現在のフレームとトリミング範囲をオーバーレイ表示
        if hasattr(robot_motion_viewer, 'viewer') and robot_motion_viewer.viewer is not None:
            robot_motion_viewer.viewer.custom_text = (
                f"SMPL-X Frame: {i}/{total_frames-1}\n"
                f"Trim Range: [{start_frame} -> {end_frame}]\n"
                f"Status: {'PAUSED' if is_paused else 'PLAYING'}\n"
                f"Press [ or ] to trim, S to save."
            )

        current_smplx_data = smplx_data_frames[i]

        # ロボットのモデルから正しい関節自由度 (dof) の数を動的に取得
        if hasattr(robot_motion_viewer, 'model') and robot_motion_viewer.model is not None:
            # qpos の全サイズからルートの7自由度（位置3 + 回転4）を引いた数が dof_pos の正しいサイズ
            num_dof = robot_motion_viewer.model.nq - 7
        else:
            num_dof = 29 # 取得できない場合のフォールバック（G1の標準的な自由度）

        # ビジュアライザを更新 (ロボットは原点固定、人間のデータだけを流す)
        robot_motion_viewer.step(
            root_pos=np.array([0.0, 0.0, 0.0]),
            root_rot=np.array([1.0, 0.0, 0.0, 0.0]),
            dof_pos=np.zeros(num_dof), # ロボットのモデルに完全に一致したサイズを指定
            human_motion_data=current_smplx_data,
            human_pos_offset=np.array([0.0, 0.0, 0.0]), 
            show_human_body_name=False,
            rate_limit=args.rate_limit,
            follow_camera=False,
        )

        # 保存処理
        if save_requested:
            if start_frame >= end_frame:
                print("❌ Error: Start frame must be less than end frame! Adjust bounds and try again.")
                save_requested = False
            else:
                out_path = args.output_file if args.output_file else args.smplx_file.replace(".npz", "_trimmed.npz")
                print(f"\n💾 Saving trimmed SMPL-X motion from frame {start_frame} to {end_frame}...")
                
                # 元の `.npz` ファイル（辞書）内の時間軸を持つ配列をスライスして保存する
                # AMASSやGMRで扱われる主要なモーション配列のキー候補
                time_keys = ['poses', 'trans', 'root_orient', 'jacobians', 'features']
                
                # データ内の一番確実なフレーム数（基準軸の長さ）を特定
                base_len = None
                for tk in time_keys:
                    if tk in orig_dict and isinstance(orig_dict[tk], np.ndarray):
                        base_len = orig_dict[tk].shape[0]
                        break
                
                if base_len is None:
                    # 見つからない場合は最大の配列サイズを持つものを時間軸と仮定
                    array_lens = [orig_dict[k].shape[0] for k in orig_dict if isinstance(orig_dict[k], np.ndarray) and orig_dict[k].ndim > 0]
                    base_len = max(array_lens) if array_lens else None

                trimmed_npz_dict = {}
                for k, v in orig_dict.items():
                    # 配列であり、かつ最初の次元の長さが特定した基準フレーム数と一致する場合のみ時間スライスを適用
                    if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == base_len:
                        # ※ただし、SMPL-Xデータの内部フレーム数と `total_frames` (30fpsリサンプリング後) 
                        # の比率を考慮してスライスインデックスを逆算します。
                        ratio = base_len / total_frames
                        orig_start = int(start_frame * ratio)
                        orig_end = int(end_frame * ratio)
                        trimmed_npz_dict[k] = v[orig_start:orig_end + 1]
                    else:
                        trimmed_npz_dict[k] = v # fpsやメタデータはそのまま保持

                np.savez(out_path, **trimmed_npz_dict)
                print(f"✨ Successfully saved trimmed SMPL-X data to: {out_path}")
                break

if __name__ == "__main__":
    main()
