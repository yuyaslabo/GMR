import pickle
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
import sys
import os


# ============================================================
# 設定
# ============================================================

if len(sys.argv) > 1:
    CSV_PATH = sys.argv[1]
else:
    CSV_PATH = "vam_motion_temp.csv"

if not os.path.exists(CSV_PATH):
    print(f"Error: File not found -> {CSV_PATH}")
    input("Press Enter to exit...")
    sys.exit(1)

df = pd.read_csv(CSV_PATH)

frames = sorted(df["frame"].unique())
num_frames = len(frames)

print(f"Frames: {num_frames}")


# ============================================================
# VaM -> MuJoCo 座標系変換
#
# VaM:
#   X = X
#   Y = height
#   Z = depth
#
# 今回のMuJoCo:
#   X = X
#   Y = VaM Z
#   Z = VaM Y
#
# position:
#   [x, y, z] -> [x, z, y]
#
# rotation:
#   R_mj = C @ R_vam @ C.T
#
# ※ Y/Z swap はdet=-1だが、
#    C R C.T による座標変換なら回転行列自体は正しい。
# ============================================================

C = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0]
])


def vam_pos_to_mujoco(pos):
    """VaM position -> MuJoCo position"""
    return np.array([
        pos[0],
        pos[2],
        pos[1]
    ], dtype=np.float64)


def vam_rot_to_mujoco(rot):
    """
    VaM rotation -> MuJoCo rotation

    rot:
        scipy Rotation

    return:
        scipy Rotation
    """
    R_vam = rot.as_matrix()

    R_mj = C @ R_vam @ C.T

    return R.from_matrix(R_mj)


# ============================================================
# Quaternion取得
# ============================================================

def get_world_rotation(frame_df, bone_id):
    """
    CSVからWorld Quaternionを取得
    CSV quaternion order:
        x, y, z, w
    """
    if bone_id not in frame_df.index:
        return R.identity()

    row = frame_df.loc[bone_id]

    q = np.array([
        row["rot_x"],
        row["rot_y"],
        row["rot_z"],
        row["rot_w"]
    ], dtype=np.float64)

    # 不正Quaternion対策
    norm = np.linalg.norm(q)

    if norm < 1e-8:
        return R.identity()

    q /= norm

    return R.from_quat(q)


# ============================================================
# Local rotation
# ============================================================

def get_local_rotation(frame_df, child_bone, parent_bone):
    """
    World rotationからLocal rotationを計算

        R_local = inverse(R_parent) * R_child

    """
    child_world = get_world_rotation(frame_df, child_bone)
    parent_world = get_world_rotation(frame_df, parent_bone)

    local = parent_world.inv() * child_world

    return local


# ============================================================
# Local rotation
# VaM -> MuJoCo
# ============================================================

def get_local_rotation_mujoco(frame_df, child_bone, parent_bone):
    """
    VaM World Quaternionから
    MuJoCo Local Quaternionを取得
    """

    local_vam = get_local_rotation(
        frame_df,
        child_bone,
        parent_bone
    )

    local_mujoco = vam_rot_to_mujoco(local_vam)

    return local_mujoco


# ============================================================
# Euler XYZ
# ============================================================

def local_euler_xyz(frame_df, child_bone, parent_bone):
    """
    Local Quaternion
        ->
    MuJoCo座標系
        ->
    XYZ Euler [rad]
    """

    rot = get_local_rotation_mujoco(
        frame_df,
        child_bone,
        parent_bone
    )

    return rot.as_euler(
        "xyz",
        degrees=False
    )


# ============================================================
# 1軸Joint
# ============================================================

def local_single_axis(
    frame_df,
    child_bone,
    parent_bone,
    axis_idx
):
    """
    Local Euler XYZから指定軸を取り出す

    axis_idx:
        0 = X
        1 = Y
        2 = Z
    """

    euler = local_euler_xyz(
        frame_df,
        child_bone,
        parent_bone
    )

    return euler[axis_idx]


# ============================================================
# GMR data
# ============================================================

root_pos = np.zeros(
    (num_frames, 3),
    dtype=np.float32
)

root_rot = np.zeros(
    (num_frames, 4),
    dtype=np.float32
)

num_dofs = 28

dof_pos = np.zeros(
    (num_frames, num_dofs),
    dtype=np.float32
)


# ============================================================
# Frame loop
# ============================================================

for idx, f in enumerate(frames):

    frame_df = df[
        df["frame"] == f
    ].set_index("bone_id")


    # ========================================================
    # 1. ROOT
    # ========================================================

    if "hipControl" in frame_df.index:

        row = frame_df.loc["hipControl"]

        # -------------------------
        # Position
        # -------------------------

        pos_vam = np.array([
            row["pos_x"],
            row["pos_y"],
            row["pos_z"]
        ], dtype=np.float64)

        pos_mujoco = vam_pos_to_mujoco(pos_vam)

        root_pos[idx] = pos_mujoco


        # -------------------------
        # Rotation
        # -------------------------

        q = np.array([
            row["rot_x"],
            row["rot_y"],
            row["rot_z"],
            row["rot_w"]
        ], dtype=np.float64)

        norm = np.linalg.norm(q)

        if norm < 1e-8:
            root_rot[idx] = [
                0.0,
                0.0,
                0.0,
                1.0
            ]
        else:

            q /= norm

            root_vam = R.from_quat(q)

            root_mujoco = vam_rot_to_mujoco(
                root_vam
            )

            root_rot[idx] = root_mujoco.as_quat()

    else:

        root_pos[idx] = [
            0.0,
            0.0,
            0.92
        ]

        root_rot[idx] = [
            0.0,
            0.0,
            0.0,
            1.0
        ]


    # ========================================================
    # 2. DOF
    # ========================================================

    dof_idx = 0


    # ========================================================
    # ABDOMEN
    #
    # pelvis -> abdomen2
    #
    # abdomen_x
    # abdomen_y
    # abdomen_z
    # ========================================================

    abdomen = local_euler_xyz(
        frame_df,
        "abdomen2Control",
        "hipControl"
    )

    dof_pos[
        idx,
        dof_idx:dof_idx + 3
    ] = abdomen

    dof_idx += 3


    # ========================================================
    # NECK
    #
    # torso -> head
    #
    # neck_x
    # neck_y
    # neck_z
    # ========================================================

    neck = local_euler_xyz(
        frame_df,
        "headControl",
        "abdomen2Control"
    )

    dof_pos[
        idx,
        dof_idx:dof_idx + 3
    ] = neck

    dof_idx += 3


    # ========================================================
    # RIGHT SHOULDER
    #
    # torso -> right upper arm
    #
    # shoulder_x
    # shoulder_y
    # shoulder_z
    # ========================================================

    r_shoulder = local_euler_xyz(
        frame_df,
        "rArmControl",
        "abdomen2Control"
    )

    dof_pos[
        idx,
        dof_idx:dof_idx + 3
    ] = r_shoulder

    dof_idx += 3


    # ========================================================
    # RIGHT ELBOW
    #
    # upper arm -> forearm
    #
    # axis = Z
    # ========================================================

    r_elbow = local_single_axis(
        frame_df,
        "rElbowControl",
        "rArmControl",
        axis_idx=2
    )

    dof_pos[
        idx,
        dof_idx
    ] = r_elbow

    dof_idx += 1


    # ========================================================
    # LEFT SHOULDER
    # ========================================================

    l_shoulder = local_euler_xyz(
        frame_df,
        "lArmControl",
        "abdomen2Control"
    )

    dof_pos[
        idx,
        dof_idx:dof_idx + 3
    ] = l_shoulder

    dof_idx += 3


    # ========================================================
    # LEFT ELBOW
    #
    # axis = Z
    # ========================================================

    l_elbow = local_single_axis(
        frame_df,
        "lElbowControl",
        "lArmControl",
        axis_idx=2
    )

    dof_pos[
        idx,
        dof_idx
    ] = l_elbow

    dof_idx += 1


    # ========================================================
    # RIGHT HIP
    #
    # pelvis -> right thigh
    #
    # hip_x
    # hip_y
    # hip_z
    # ========================================================

    r_hip = local_euler_xyz(
        frame_df,
        "rThighControl",
        "hipControl"
    )

    dof_pos[
        idx,
        dof_idx:dof_idx + 3
    ] = r_hip

    dof_idx += 3


    # ========================================================
    # RIGHT KNEE
    #
    # thigh -> shin
    #
    # axis = Y
    # ========================================================

    r_knee = local_single_axis(
        frame_df,
        "rKneeControl",
        "rThighControl",
        axis_idx=1
    )

    dof_pos[
        idx,
        dof_idx
    ] = r_knee

    dof_idx += 1


    # ========================================================
    # RIGHT ANKLE
    #
    # shin -> foot
    #
    # ankle_x
    # ankle_y
    # ankle_z
    # ========================================================

    r_ankle = local_euler_xyz(
        frame_df,
        "rFootControl",
        "rKneeControl"
    )

    dof_pos[
        idx,
        dof_idx:dof_idx + 3
    ] = r_ankle

    dof_idx += 3


    # ========================================================
    # LEFT HIP
    # ========================================================

    l_hip = local_euler_xyz(
        frame_df,
        "lThighControl",
        "hipControl"
    )

    dof_pos[
        idx,
        dof_idx:dof_idx + 3
    ] = l_hip

    dof_idx += 3


    # ========================================================
    # LEFT KNEE
    #
    # axis = Y
    # ========================================================

    l_knee = local_single_axis(
        frame_df,
        "lKneeControl",
        "lThighControl",
        axis_idx=1
    )

    dof_pos[
        idx,
        dof_idx
    ] = l_knee

    dof_idx += 1


    # ========================================================
    # LEFT ANKLE
    # ========================================================

    l_ankle = local_euler_xyz(
        frame_df,
        "lFootControl",
        "lKneeControl"
    )

    dof_pos[
        idx,
        dof_idx:dof_idx + 3
    ] = l_ankle

    dof_idx += 3


    # ========================================================
    # Debug
    # ========================================================

    if idx == 0:

        print()
        print("========== First Frame ==========")
        print("root_pos :", root_pos[idx])
        print("root_rot :", root_rot[idx])
        print("dof_pos  :", np.round(dof_pos[idx], 4))
        print("DOF count:", dof_idx)
        print("=================================")
        print()


# ============================================================
# GMR dictionary
# ============================================================

gmr_data = {
    "fps": 30,
    "root_pos": root_pos,
    "root_rot": root_rot,
    "dof_pos": dof_pos,
    "local_body_pos": None,
    "link_body_list": None
}


# ============================================================
# Save
# ============================================================

gmr_output_path = "gmr_temp.pkl"

with open(
    gmr_output_path,
    "wb"
) as f:

    pickle.dump(
        gmr_data,
        f
    )


# ============================================================
# Final diagnostics
# ============================================================

print()
print("========================================")
print("GMR PKL created")
print("========================================")
print(f"Output : {gmr_output_path}")
print(f"Frames : {num_frames}")
print(f"FPS    : 30")
print(f"DOF    : {dof_pos.shape}")
print()
print("DOF order:")
print("  0-2   abdomen XYZ")
print("  3-5   neck XYZ")
print("  6-8   right shoulder XYZ")
print("  9     right elbow Z")
print("  10-12 left shoulder XYZ")
print("  13    left elbow Z")
print("  14-16 right hip XYZ")
print("  17    right knee Y")
print("  18-20 right ankle XYZ")
print("  21-23 left hip XYZ")
print("  24    left knee Y")
print("  25-27 left ankle XYZ")
print()