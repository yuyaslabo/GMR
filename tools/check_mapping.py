import sys
# MimicKitがインストールされている環境で実行してください
from mimickit.anim.motion import Motion

# 既存のサンプル、またはあなたが作成したpklファイルを指定
motion_path = "data/motions/humanoid/humanoid_walk.pkl"
motion = Motion(motion_path)

print(f"--- 配列インデックスのマッピング対応表 ---")
print(f"frames[i][0] : フレーム持続時間 (duration)")
print(f"frames[i][1] : ルート (pelvis) 位置 X")
print(f"frames[i][2] : ルート (pelvis) 位置 Y")
print(f"frames[i][3] : ルート (pelvis) 位置 Z")
print(f"frames[i][4] : ルート (pelvis) 回転 X")
print(f"frames[i][5] : ルート (pelvis) 回転 Y")
print(f"frames[i][6] : ルート (pelvis) 回転 Z")

# 注: MimicKitの内部実装によって、Motionクラスが保持する
# ジョイントの並び順（骨格木構造のパース結果）を取得して表示します
if hasattr(motion, '_joints') or hasattr(motion, 'joints'):
    # バージョンによってプロパティ名が異なる場合があるため安全に取得
    joints = getattr(motion, '_joints', getattr(motion, 'joints', []))
    
    current_idx = 7
    for j in joints:
        # ルート（通常は最初に出てくる）は位置で処理済みなので除外、またはカウント調整
        if j.name == "root" or j.name == "pelvis":
            continue
        print(f"frames[i][{current_idx}:{current_idx+3}] : ジョイント '{j.name}' の3D回転ベクトル")
        current_idx += 3
else:
    print("\n※詳細なジョイント階層は、お使いの 'data/assets/humanoid.xml' の <body name='...'> の登場順（上から順）の3要素ずつに相当します。")
