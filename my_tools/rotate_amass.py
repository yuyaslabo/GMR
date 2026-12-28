import sys
import os
import argparse
import numpy as np
from scipy.spatial.transform import Rotation as R

def main():
    # 引数パースの構築（従来の sys.argv から argparse へ移行して手動対応）
    parser = argparse.ArgumentParser(description="AMASS .npz ファイルのZ軸回転補正・原点修正スクリプト")
    parser.add_argument("npz_path", type=str, help="対象の .npz ファイルのパス")
    parser.add_argument("--manual_deg", type=float, default=None, 
                        help="手動で指定するZ軸まわりの回転量（度数法）。指定時は自動計算をスキップします。")
    
    args = parser.parse_args()
    npz_path = args.npz_path
    
    # 1. .npz ファイルの確実な読み込みとデータ展開
    try:
        with np.load(npz_path, allow_pickle=True) as loader:
            data = {key: loader[key] for key in loader.files}
    except Exception as e:
        print(f"    -> [Error] ファイルの読み込みに失敗しました: {e}")
        sys.exit(1)

    # 2. AMASSのデータ形式の自動判別
    if 'root_orient' in data:
        root_orient = np.array(data['root_orient'], dtype=np.float32)
        has_separate_root = True
    elif 'poses' in data:
        poses_data = np.array(data['poses'], dtype=np.float32)
        root_orient = poses_data[:, :3]
        has_separate_root = False
    else:
        print(f"    -> [Error] 'root_orient' または 'poses' キーが見つかりません。")
        sys.exit(1)

    if 'trans' not in data:
        print(f"    -> [Error] 位置データ 'trans' キーが見つかりません。")
        sys.exit(1)

    trans = np.array(data['trans'], dtype=np.float32)

    # --------------------------------------------------------------------
    # Z軸回転オフセット（yaw_offset）の決定
    # --------------------------------------------------------------------
    if args.manual_deg is not None:
        # 【手動モード】ユーザーがバッチ側で「2」を選び、指定した角度をそのままラジアンにして適用
        yaw_offset = np.radians(args.manual_deg)
        print(f"    -> [手動補正モード適用] ユーザー指定値: {args.manual_deg:.1f}° に基づき回転を強制実行します。")
    else:
        # 【自動モード】従来の約0.5秒分の広域平均ロジック（デフォルト）
        max_check = 60 if len(root_orient) >= 120 else 30
        check_frames = min(max_check, len(root_orient), max(1, len(root_orient) // 2))
        
        yaw_list = []
        for t in range(check_frames):
            r_t = R.from_rotvec(root_orient[t])
            yaw_t = r_t.as_euler('xyz')[2] # 各フレームのZ軸まわりの回転（Yaw）を取得
            yaw_list.append(yaw_t)

        # 角度の平均計算（境界を考慮した安全なベクトル合成平均）
        avg_cos = np.mean([np.cos(y) for y in yaw_list])
        avg_sin = np.mean([np.sin(y) for y in yaw_list])
        yaw_avg = np.arctan2(avg_sin, avg_cos) # 約0.5秒間の進行方向の平均方位

        # 特性である「0指定でY軸マイナスを向く」に合わせ、平均角度を引いてから +90度(+π/2) します
        yaw_offset = 0.0 - yaw_avg + (np.pi / 2.0)

        # 角度を -π から +π の範囲に正規化（安全策）
        yaw_offset = (yaw_offset + np.pi) % (2.0 * np.pi) - np.pi

        print(f"    -> [広域平均補正検出] 検査フレーム数: {check_frames}F (約{check_frames/60:.2f}秒分)")
        print(f"    -> [方位解析] 動き出し平均Yaw: {np.degrees(yaw_avg):.1f}°")
        print(f"    -> [回転実行] Z軸まわりに {np.degrees(yaw_offset):.1f}° の回転補正を行います（真の正面へ）。")

    # 6. 回転補正の実行
    r_offset = R.from_euler('z', yaw_offset)

    # ① 位置（trans）のXY平面上での回転移動
    trans_xy = trans[:, :2]
    rot_matrix_2d = r_offset.as_matrix()[:2, :2]
    trans[:, :2] = np.dot(trans_xy, rot_matrix_2d.T)

    # ② ルート回転（root_orient）の補正計算
    for t in range(len(root_orient)):
        r_current = R.from_rotvec(root_orient[t])
        r_new = r_offset * r_current # 左乗算によるグローバル方位の回転補正
        root_orient[t] = r_new.as_rotvec()

    # 7. 第1フレーム (t=0) の位置を (X=0, Y=0) の原点にリセットする処理
    start_x_offset = trans[0, 0]
    start_y_offset = trans[0, 1]
    
    print(f"    -> [原点修正] 初期位置 (X: {start_x_offset:.3f}, Y: {start_y_offset:.3f}) を (0.0, 0.0) へ平行移動しました。")
    
    # 全フレームのXY座標から、第1フレームのズレを一斉に引き算（平行移動）
    trans[:, 0] -= start_x_offset
    trans[:, 1] -= start_y_offset

    # 8. 変更したデータを辞書へ書き戻し、元のフォーマットを壊さずに保存
    data['trans'] = trans
    if has_separate_root:
        data['root_orient'] = root_orient
    else:
        poses_data[:, :3] = root_orient
        data['poses'] = poses_data

    # .npz として完全に上書き保存
    try:
        np.savez(npz_path, **data)
    except Exception as e:
        print(f"    -> [Error] .npz の書き込み保存に失敗しました: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
