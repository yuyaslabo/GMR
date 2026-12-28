import pickle
import numpy as np
import pandas as pd
from io import StringIO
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
print(num_frames)

# 配列の初期化
root_pos = np.zeros((num_frames, 3), dtype=np.float32)
root_rot = np.zeros((num_frames, 4), dtype=np.float32)
# XMLにあるジョイントの総自由度(DoF)は 28軸 (3+3+3+1+3+1+3+1+3+3+1+3 = 28)
num_dofs = 28 
dof_pos = np.zeros((num_frames, num_dofs), dtype=np.float32)
HEIGHT_OFFSET = 1.15

# 各フレームのルート位置・回転を抽出
for idx, f in enumerate(frames):
    frame_df = df[df['frame'] == f].set_index('bone_id')
    
    if 'hipControl' in frame_df.index:
        row = frame_df.loc['hipControl']
        
        # 💡 【軸の組み替え】CSVのY（高さ）をMuJoCoのZ（3番目）に配置します
        # CSVのX -> MuJoCoのX (1番目)
        # CSVのZ -> MuJoCoのY (2番目)
        # CSVのY -> MuJoCoのZ (3番目・高さ)
        # ここで、足裏原点(0.92)から骨盤位置への調整として、必要なら数値を足し引きします
        
        mujoco_x = row['pos_x']
        mujoco_y = row['pos_z']  # CSVの奥行きZをMuJoCoのYへ
        mujoco_z = row['pos_y'] + HEIGHT_OFFSET # CSVの高さYをMuJoCoのZへ（＝高さになる）
        
        # もしこれでもまだ埋まる場合は、ここで mujoco_z に直接数値を足してください
        # 例: mujoco_z = row['pos_y'] + 0.15
        
        root_pos[idx] = [mujoco_x, mujoco_y, mujoco_z]
        
        # 回転クォータニオンも同様に格納 (一旦そのまま渡します)
        root_rot[idx] = [row['rot_x'], row['rot_y'], row['rot_z'], row['rot_w']]
    else:
        # データがない場合のフォールバック（MuJoCoのZ軸=3番目を1.05mの高さにする）
        root_pos[idx] = [0.0, 0.0, 0.05]
        root_rot[idx] = [0.0, 0.0, 0.0, 1.0]

# GMR形式の辞書を作成
gmr_data = {
    'fps': 30,
    'root_pos': root_pos,
    'root_rot': root_rot,
    'dof_pos': dof_pos, # 一旦すべての関節角度を0.0（直立）として出力
    'local_body_pos': None,
    'link_body_list': None
}

# 保存
gmr_output_path = "gmr_temp.pkl"
with open(gmr_output_path, 'wb') as f:
    pickle.dump(gmr_data, f)

print(f"GMR中間ファイルの作成が完了しました: {gmr_output_path}")
