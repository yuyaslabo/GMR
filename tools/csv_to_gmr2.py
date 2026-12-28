import pickle
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R  # spatial を追加
import sys
import os

if len(sys.argv) > 1:
    CSV_PATH = sys.argv[1]
else:
    CSV_PATH = "vam_motion_temp.csv"
 
if not os.path.exists(CSV_PATH):
    print(f"Error: File not found -> {CSV_PATH}")
    input("Press Enter to exit...")
    sys.exit()

df = pd.read_csv(CSV_PATH)

frames = sorted(df['frame'].unique())
num_frames = len(frames)

# GMRデータの初期化
root_pos = np.zeros((num_frames, 3), dtype=np.float32)
root_rot = np.zeros((num_frames, 4), dtype=np.float32)
num_dofs = 28  # あなたのXMLの総可動軸数
dof_pos = np.zeros((num_frames, num_dofs), dtype=np.float32)

def extract_euler(frame_df, bone_id, seq='xyz'):
    """指定したボーンのクォータニオンを読み込み、指定した軸順のオイラー角(ラジアン)に変換"""
    if bone_id in frame_df.index:
        row = frame_df.loc[bone_id]
        q = [row['rot_x'], row['rot_y'], row['rot_z'], row['rot_w']]
        # CSVのクォータニオンにエラー(All 0など)がないかチェックして変換
        if np.allclose(q, 0):
            return [0.0, 0.0, 0.0]
        r = R.from_quat(q)
        return r.as_euler(seq, degrees=False).tolist()
    return [0.0, 0.0, 0.0]

def extract_single_axis(frame_df, bone_id, axis_idx=0):
    """1軸のジョイント（肘や膝など）用。オイラー角の特定の1軸だけを抽出"""
    return extract_euler(frame_df, bone_id)[axis_idx]

# 各フレームの全ジョイントデータをXMLの厳密な定義順にパッキング
for idx, f in enumerate(frames):
    frame_df = df[df['frame'] == f].set_index('bone_id')
    
    # --- 1. ルート (pelvis) の位置と回転 (軸入れ替えを適用) ---
    if 'hipControl' in frame_df.index:
        row = frame_df.loc['hipControl']
        # 前回の成功パターン：CSVのYをMuJoCoのZ（高さ）にマッピング
        root_pos[idx] = [row['pos_x'], row['pos_z'], row['pos_y']]
        root_rot[idx] = [row['rot_x'], row['rot_y'], row['rot_z'], row['rot_w']]
    else:
        root_pos[idx] = [0.0, 0.0, 0.92]
        root_rot[idx] = [0.0, 0.0, 0.0, 1.0]

    # --- 2. 全身の可動ジョイント (合計28DoF) をXMLの上からの登場順に格納 ---
    dof_idx = 0
    
    # 胴体 (abdomen_x, y, z) -> 3 DoF
    torso_rot = extract_euler(frame_df, 'abdomen2Control', seq='xyz')
    dof_pos[idx, dof_idx:dof_idx+3] = torso_rot
    dof_idx += 3
    
    # 首・頭 (neck_x, y, z) -> 3 DoF
    head_rot = extract_euler(frame_df, 'headControl', seq='xyz')
    dof_pos[idx, dof_idx:dof_idx+3] = head_rot
    dof_idx += 3
    
    # 右肩 (right_shoulder_x, y, z) -> 3 DoF
    r_shoulder = extract_euler(frame_df, 'rArmControl', seq='xyz')
    dof_pos[idx, dof_idx:dof_idx+3] = r_shoulder
    dof_idx += 3
    
    # 右肘 (right_elbow) -> 1 DoF
    dof_pos[idx, dof_idx] = extract_single_axis(frame_df, 'rElbowControl', axis_idx=2) # Z軸
    dof_idx += 1
    
    # 左肩 (left_shoulder_x, y, z) -> 3 DoF
    l_shoulder = extract_euler(frame_df, 'lArmControl', seq='xyz')
    dof_pos[idx, dof_idx:dof_idx+3] = l_shoulder
    dof_idx += 3
    
    # 左肘 (left_elbow) -> 1 DoF
    dof_pos[idx, dof_idx] = extract_single_axis(frame_df, 'lElbowControl', axis_idx=2) # Z軸
    dof_idx += 1
    
    # 右股関節 (right_hip_x, y, z) -> 3 DoF
    r_hip = extract_euler(frame_df, 'rThighControl', seq='xyz')
    dof_pos[idx, dof_idx:dof_idx+3] = r_hip
    dof_idx += 3
    
    # 右膝 (right_knee) -> 1 DoF
    dof_pos[idx, dof_idx] = extract_single_axis(frame_df, 'rKneeControl', axis_idx=1) # Y軸
    dof_idx += 1
    
    # 右足首 (right_ankle_x, y, z) -> 3 DoF
    r_ankle = extract_euler(frame_df, 'rFootControl', seq='xyz')
    dof_pos[idx, dof_idx:dof_idx+3] = r_ankle
    dof_idx += 3
    
    # 左股関節 (left_hip_x, y, z) -> 3 DoF
    l_hip = extract_euler(frame_df, 'lThighControl', seq='xyz')
    dof_pos[idx, dof_idx:dof_idx+3] = l_hip
    dof_idx += 3
    
    # 左膝 (left_knee) -> 1 DoF
    dof_pos[idx, dof_idx] = extract_single_axis(frame_df, 'lKneeControl', axis_idx=1) # Y軸
    dof_idx += 1
    
    # 左足首 (left_ankle_x, y, z) -> 3 DoF
    l_ankle = extract_euler(frame_df, 'lFootControl', seq='xyz')
    dof_pos[idx, dof_idx:dof_idx+3] = l_ankle
    dof_idx += 3

# GMR形式の辞書にまとめる
gmr_data = {
    'fps': 30,
    'root_pos': root_pos,
    'root_rot': root_rot,
    'dof_pos': dof_pos,
    'local_body_pos': None,
    'link_body_list': None
}

gmr_output_path = "gmr_temp.pkl"
with open(gmr_output_path, 'wb') as f:
    pickle.dump(gmr_data, f)

print(f"✅ 全関節のクォータニオンを反映したGMRファイルを作成しました: {gmr_output_path}")
