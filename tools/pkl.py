import pickle
import argparse
import os

def create_static_motion(input_path, output_path, duration_seconds=5.0):
    # 1. データの読み込み
    print(f"Loading: {input_path}")
    with open(input_path, 'rb') as f:
        data = pickle.load(f)
    
    fps = data.get('fps', 120.0)
    
    # 2. 最初のフレーム（インデックス0）を取得
    first_frame = data['frames'][0]
    
    # 3. 指定した秒数分、最初のフレームを複製する（例: 5秒 × 120fps = 600フレーム）
    total_frames = int(duration_seconds * fps)
    static_frames = [first_frame] * total_frames
    
    # 4. データを構築（プッシュリカバリー用にループモードは通常1[Loop]または適正値に設定）
    output_data = {
        'loop_mode': data.get('loop_mode', 1),
        'fps': fps,
        'frames': static_frames
    }
    
    # 5. 保存
    os.makedirs(os.path.dirname(output_path)) if os.path.dirname(output_path) else None
    with open(output_path, 'wb') as f:
        pickle.dump(output_data, f)
        
    print(f"Successfully generated static motion for Push Recovery!")
    print(f"Target Duration: {duration_seconds} sec @ {fps} FPS")
    print(f"Total Frames generated: {len(output_data['frames'])}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="プッシュリカバリー学習用に、最初の1フレームを複製した静止教師データを生成します。")
    parser.add_argument("input_file", help="入力する .pkl ファイルのパス")
    parser.add_argument("output_file", help="出力する .pkl ファイルのパス")
    parser.add_argument("--sec", type=float, default=5.0, help="静止ポーズを維持する秒数 (デフォルト: 5.0秒)")
    
    args = parser.parse_args()
    create_static_motion(args.input_file, args.output_file, args.sec)
