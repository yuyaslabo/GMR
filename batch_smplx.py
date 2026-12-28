
import os
import subprocess
import sys

# ==================== 設定 ====================
SEARCH_ROOT = "./smplx"
ROTATE_SCRIPT_PATH = "./my_tools/rotate_amass.py"
SCRIPT_PATH = "scripts/smplx_to_robot.py"  # 厳守するスクリプトパス
SMOOTH_SCRIPT_PATH = "./my_tools/smooth_g1.py"
SMOOTH_ENABLED = True
SMOOTH_ROOT_SIGMA = 1.0
SMOOTH_ROTATION_SIGMA = 1.0
SMOOTH_DOF_SIGMA = 1.5
HAMPEL_ENABLED = True
HAMPEL_WINDOW = 5  # 30 FPS基準の全窓幅（奇数）
HAMPEL_THRESHOLD = 3.0
HAMPEL_MIN_DEVIATION = 0.05  # rad
CORRECT_SCRIPT_PATH = "./my_tools/rotate_g1.py"
MIMICKIT_SCRIPT_PATH = "./tools/gmr_to_mimickit/gmr_to_mimickit.py"
OUTPUT_DIR = "./output_smplx"
ROBOT_NAME = "unitree_g1"
# ==============================================
def batch_convert_strict():
    print("--- [厳守モード] リターゲット ＆ スムージング ＆ 補正 ＆ MimicKit変換を開始します ---")
    print(f"探索フォルダ: {SEARCH_ROOT}")
    print(f"最終出力フォルダ: {OUTPUT_DIR}")



    os.makedirs(OUTPUT_DIR, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()

    count = 0

    for dirpath, dirnames, filenames in os.walk(SEARCH_ROOT):
        for filename in filenames:
            if not filename.endswith(".npz"):
                continue

            count += 1
            input_file = os.path.join(dirpath, filename)
            name_without_ext, _ = os.path.splitext(filename)

            output_file = os.path.join(OUTPUT_DIR, f"{name_without_ext}.pkl")
            smoothed_file = os.path.join(OUTPUT_DIR, f"{name_without_ext}_smoothed.pkl")
            corrected_file = os.path.join(OUTPUT_DIR, f"{name_without_ext}_corrected.pkl")
            mimic_file = os.path.join(OUTPUT_DIR, f"{name_without_ext}_mimic.pkl")

            print("\n==================================================")
            print(f"[{count}] [処理対象]: {filename}")
            print(f"    入力パス: {input_file}")
            print(f"    リターゲット出力: {output_file}")
            print(f"    スムージング出力: {smoothed_file}")
            print(f"    補正後出力: {corrected_file}")
            print(f"    MimicKit出力: {mimic_file}")
            print("==================================================")

            while True:
                # 第1段階：リターゲット
                strict_command = [
                    sys.executable, SCRIPT_PATH,
                    "--smplx_file", input_file,
                    "--robot", ROBOT_NAME,
                    "--save_path", output_file,
                    "--rate_limit"
                ]

                try:
                    old_mtime = os.stat(output_file).st_mtime_ns if os.path.isfile(output_file) else None
                    subprocess.run(strict_command, check=True, env=env)
                    if not os.path.isfile(output_file) or os.stat(output_file).st_mtime_ns == old_mtime:
                        print("    -> [SKIP]: モーションが保存されませんでした。")
                        break
                    print(f"    -> [リターゲット成功]: {output_file}")
                except subprocess.CalledProcessError:
                    print("    -> [エラー]: リターゲットに失敗しました。")
                    if input("リターゲットを再試行しますか？ (y/n): ").strip().lower() == "y":
                        continue
                    break

                # 第2段階：モーションのスムージング
                correction_input = output_file
                if SMOOTH_ENABLED or HAMPEL_ENABLED:
                    smooth_command = [
                        sys.executable, SMOOTH_SCRIPT_PATH,
                        "--robot_motion_path", output_file,
                        "--save_path", smoothed_file,
                        "--root_sigma", str(SMOOTH_ROOT_SIGMA if SMOOTH_ENABLED else 0.0),
                        "--rotation_sigma", str(SMOOTH_ROTATION_SIGMA if SMOOTH_ENABLED else 0.0),
                        "--dof_sigma", str(SMOOTH_DOF_SIGMA if SMOOTH_ENABLED else 0.0),
                        "--hampel_window", str(HAMPEL_WINDOW),
                        "--hampel_threshold", str(HAMPEL_THRESHOLD),
                        "--hampel_min_deviation", str(HAMPEL_MIN_DEVIATION),
                    ]
                    if not HAMPEL_ENABLED:
                        smooth_command.append("--no_hampel")
                    try:
                        subprocess.run(smooth_command, check=True, env=env)
                        correction_input = smoothed_file
                        print(f"    -> [スムージング成功]: {smoothed_file}")
                    except subprocess.CalledProcessError:
                        print("    -> [エラー]: スムージングに失敗しました。")
                        if input("リターゲットから再試行しますか？ (y/n): ").strip().lower() == "y":
                            continue
                        break

                # 第3段階：原点・Yaw補正とViewer確認
                correct_command = [
                    sys.executable, CORRECT_SCRIPT_PATH,
                    "--robot_motion_path", correction_input,
                    "--robot", ROBOT_NAME,
                    "--save_path", corrected_file
                ]

                try:
                    old_mtime = os.stat(corrected_file).st_mtime_ns if os.path.isfile(corrected_file) else None
                    subprocess.run(correct_command, check=True, env=env)
                    if not os.path.isfile(corrected_file) or os.stat(corrected_file).st_mtime_ns == old_mtime:
                        print("    -> [SKIP]: 補正モーションが保存されませんでした。")
                        break
                    print(f"    -> [補正処理終了]: {corrected_file}")
                except subprocess.CalledProcessError:
                    print("    -> [エラー]: 補正・Viewer処理に失敗しました。")
                    if input("リターゲットから再試行しますか？ (y/n): ").strip().lower() == "y":
                        continue
                    break
                    
                while True:
                    loop_mode = input(
                        f"[{filename}] Loop modeを選択してください (clamp/wrap): "
                    ).strip().lower()
                    if loop_mode in ("clamp", "wrap"):
                        break
                    print("[ERROR] clamp または wrap を入力してください。")

                # 第4段階：MimicKit形式へ変換
                mimic_command = [
                    sys.executable, MIMICKIT_SCRIPT_PATH,
                    "--input_file", corrected_file,
                    "--output_file", mimic_file,
                    "--loop", loop_mode
                ]

                try:
                    subprocess.run(mimic_command, check=True, env=env)
                    print(f"    -> [MimicKit変換成功]: {mimic_file}")
                except subprocess.CalledProcessError:
                    print("    -> [エラー]: MimicKit変換に失敗しました。")
                    if input("MimicKit変換を再試行しますか？ (y/n): ").strip().lower() == "y":
                        continue
                    break

                break

    print(f"\n--- すべての処理が完了しました (総ファイル数: {count}) ---")

if __name__ == "__main__":
    batch_convert_strict()