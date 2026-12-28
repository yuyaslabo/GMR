import gymnasium.spaces as spaces
import numpy as np
import torch

import engines.engine as engine
import envs.deepmimic_env as deepmimic_env
import util.circular_buffer as circular_buffer
import util.torch_util as torch_util

class AMPEnv(deepmimic_env.DeepMimicEnv):
    def __init__(self, env_config, engine_config, num_envs, device, visualize, record_video=False):
        self._num_disc_obs_steps = env_config["num_disc_obs_steps"]
        self._disc_dof_vel_obs = env_config.get("disc_dof_vel_obs", True)
        self._proj_radius = 0.1
        self._num_projectiles = int(env_config.get("num_projectiles", 1))
        self._proj_dist_min = float(env_config.get("proj_dist_min", 8.0))
        self._proj_dist_max = float(env_config.get("proj_dist_max", 10.0))
        self._proj_h_min = max(float(env_config.get("proj_h_min", 0.5)), self._proj_radius)
        self._proj_h_max = float(env_config.get("proj_h_max", 2.5))
        self._proj_speed_min = float(env_config.get("proj_speed_min", 12.0))
        self._proj_speed_max = float(env_config.get("proj_speed_max", 15.0))
        self._proj_trigger_time_min = float(env_config.get("proj_trigger_time_min", 1.0))
        self._proj_trigger_time_max = float(env_config.get("proj_trigger_time_max", 4.0))
        self._proj_aim_noise_scale = float(env_config.get("proj_aim_noise_scale", 0.1))
        assert self._num_projectiles > 0
        assert self._proj_dist_min <= self._proj_dist_max
        assert self._proj_h_min <= self._proj_h_max
        assert self._proj_speed_min <= self._proj_speed_max
        assert self._proj_trigger_time_min <= self._proj_trigger_time_max
        self._proj_ids = []
        super().__init__(env_config=env_config, engine_config=engine_config, num_envs=num_envs, device=device,
                         visualize=visualize, record_video=record_video)
        return

    def _build_envs(self, config, num_envs):
        self._proj_ids = []
        super()._build_envs(config, num_envs)
        return

    def _build_env(self, env_id, config):
        super()._build_env(env_id, config)
        for proj_idx in range(self._num_projectiles):
            proj_id = self._build_projectile(env_id, proj_idx)
            if env_id == 0:
                self._proj_ids.append(proj_id)
            else:
                assert self._proj_ids[proj_idx] == proj_id
        return

    def _build_projectile(self, env_id, proj_idx):
        proj_asset_file = "data/assets/objects/dodgeball.xml"
        start_pos = np.array([10.0 + proj_idx, 10.0, self._proj_radius], dtype=np.float32)
        start_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        proj_id = self._engine.create_obj(env_id=env_id,
                                          obj_type=engine.ObjType.rigid,
                                          asset_file=proj_asset_file,
                                          name="projectile{:d}".format(proj_idx),
                                          start_pos=start_pos,
                                          start_rot=start_rot,
                                          color=[0.9725, 0.42, 0.1137])
        return proj_id

    def _build_sim_tensors(self, config):
        super()._build_sim_tensors(config)
        num_envs = self.get_num_envs()
        self._proj_trigger_times = torch.zeros([num_envs, self._get_num_projectiles()],
                                               device=self._device, dtype=torch.float)
        self._prev_proj_vel = torch.zeros([num_envs, self._get_num_projectiles(), 3],
                                          device=self._device, dtype=torch.float)
        proj_target_body = config["proj_target_body"]
        self._proj_target_body_id = int(self._build_body_ids_tensor([proj_target_body])[0].item())
        return

    def _get_num_projectiles(self):
        return len(self._proj_ids)

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        self._record_proj_vel()
        return

    def _record_proj_vel(self):
        _, proj_vel = self._get_proj_states()
        self._prev_proj_vel[:] = proj_vel
        return

    def _sample_proj_trigger_dt(self, n, num_projectiles):
        rand_dt = torch.rand([n, num_projectiles], device=self._device, dtype=torch.float)
        rand_dt = (self._proj_trigger_time_max - self._proj_trigger_time_min) * rand_dt + self._proj_trigger_time_min
        return rand_dt

    def _build_inactive_proj_pos(self, n, proj_idx):
        pos = torch.zeros([n, 3], device=self._device, dtype=torch.float)
        pos[:, 0] = 10.0 + proj_idx
        pos[:, 1] = 10.0
        pos[:, 2] = self._proj_radius
        return pos

    def _get_proj_states(self):
        proj_pos = []
        proj_vel = []
        for proj_id in self._proj_ids:
            proj_pos.append(self._engine.get_root_pos(proj_id))
            proj_vel.append(self._engine.get_root_vel(proj_id))
        proj_pos = torch.stack(proj_pos, dim=1)
        proj_vel = torch.stack(proj_vel, dim=1)
        return proj_pos, proj_vel

    def get_disc_obs_space(self):
        disc_obs = self.fetch_disc_obs_demo(1)
        disc_obs_shape = list(disc_obs.shape[1:])
        disc_obs_dtype = torch_util.torch_dtype_to_numpy(disc_obs.dtype)
        disc_obs_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=disc_obs_shape,
            dtype=disc_obs_dtype,
        )
        return disc_obs_space

    def get_num_disc_obs_steps(self):
        return self._num_disc_obs_steps

    def fetch_disc_obs_demo(self, num_samples):
        motion_ids, motion_times0 = self._sample_motion_times(num_samples)
        disc_obs = self._compute_disc_obs_demo(motion_ids, motion_times0)
        return disc_obs

    def _compute_disc_obs_demo(self, motion_ids, motion_times0):
        root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel, body_pos = self._fetch_disc_demo_data(motion_ids, motion_times0)
        
        if (self._track_global_root()):
            ref_root_pos = torch.zeros_like(root_pos[..., -1, :])
            ref_root_rot = torch.zeros_like(root_rot[..., -1, :])
            ref_root_rot[..., -1] = 1
        else:
            ref_root_pos = root_pos[..., -1, :]
            ref_root_rot = root_rot[..., -1, :]
            
        if (self._has_key_bodies()):
            key_pos = body_pos[..., self._key_body_ids, :]
        else:
            key_pos = torch.zeros([0], device=self._device)
        
        disc_obs = compute_disc_obs(ref_root_pos=ref_root_pos,
                                  ref_root_rot=ref_root_rot,
                                  root_pos=root_pos,
                                  root_rot=root_rot, 
                                  root_vel=root_vel,
                                  root_ang_vel=root_ang_vel,
                                  joint_rot=joint_rot,
                                  dof_vel=dof_vel,
                                  key_pos=key_pos,
                                  global_obs=self._global_obs,
                                  root_height_obs=self._root_height_obs,
                                  dof_vel_obs=self._disc_dof_vel_obs)
        return disc_obs

    def _fetch_disc_demo_data(self, motion_ids, motion_times0):
        num_samples = motion_ids.shape[0]

        motion_ids = torch.tile(motion_ids.unsqueeze(-1), [1, self._num_disc_obs_steps])
        motion_times = motion_times0.unsqueeze(-1)
        time_steps = -self._engine.get_timestep() * torch.arange(0, self._num_disc_obs_steps, device=self._device)
        time_steps = torch.flip(time_steps, dims=[0])
        motion_times = motion_times + time_steps

        motion_ids = motion_ids.view(-1)
        motion_times = motion_times.view(-1)
        root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel = self._motion_lib.calc_motion_frame(motion_ids, motion_times)
        
        body_pos, _ = self._kin_char_model.forward_kinematics(root_pos, root_rot, joint_rot)

        root_pos = torch.reshape(root_pos, shape=[num_samples, self._num_disc_obs_steps, root_pos.shape[-1]])
        root_rot = torch.reshape(root_rot, shape=[num_samples, self._num_disc_obs_steps, root_rot.shape[-1]])
        root_vel = torch.reshape(root_vel, shape=[num_samples, self._num_disc_obs_steps, root_vel.shape[-1]])
        root_ang_vel = torch.reshape(root_ang_vel, shape=[num_samples, self._num_disc_obs_steps, root_ang_vel.shape[-1]])
        joint_rot = torch.reshape(joint_rot, shape=[num_samples, self._num_disc_obs_steps, joint_rot.shape[-2], joint_rot.shape[-1]])
        dof_vel = torch.reshape(dof_vel, shape=[num_samples, self._num_disc_obs_steps, dof_vel.shape[-1]])
        body_pos = torch.reshape(body_pos, shape=[num_samples, self._num_disc_obs_steps, body_pos.shape[-2], body_pos.shape[-1]])
        
        return root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel, body_pos

    def _build_data_buffers(self):
        super()._build_data_buffers()
        self._build_disc_obs_buffers()
        self._info["disc_obs"] = self._disc_obs_buf
        return

    def _build_disc_obs_buffers(self):
        num_envs = self.get_num_envs()
        n = self._num_disc_obs_steps
        
        char_id = self._get_char_id()
        root_pos = self._engine.get_root_pos(char_id)
        root_rot = self._engine.get_root_rot(char_id)
        root_vel = self._engine.get_root_vel(char_id)
        root_ang_vel = self._engine.get_root_ang_vel(char_id)
        dof_pos = self._engine.get_dof_pos(char_id)
        dof_vel = self._engine.get_dof_vel(char_id)
        body_pos = self._engine.get_body_pos(char_id)
        
        joint_rot = self._kin_char_model.dof_to_rot(dof_pos)

        self._disc_hist_root_pos = circular_buffer.CircularBuffer(batch_size=num_envs,
                                                                 buffer_len=n, 
                                                                 shape=root_pos.shape[1:],
                                                                 dtype=root_pos.dtype,
                                                                 device=self._device)

        self._disc_hist_root_rot = circular_buffer.CircularBuffer(batch_size=num_envs,
                                                                 buffer_len=n,
                                                                 shape=root_rot.shape[1:],
                                                                 dtype=root_rot.dtype,
                                                                 device=self._device)

        self._disc_hist_root_vel = circular_buffer.CircularBuffer(batch_size=num_envs,
                                                                 buffer_len=n,
                                                                 shape=root_vel.shape[1:],
                                                                 dtype=root_vel.dtype,
                                                                 device=self._device)
        
        self._disc_hist_root_ang_vel = circular_buffer.CircularBuffer(batch_size=num_envs,
                                                                     buffer_len=n,
                                                                     shape=root_ang_vel.shape[1:],
                                                                     dtype=root_ang_vel.dtype,
                                                                     device=self._device)
        
        self._disc_hist_joint_rot = circular_buffer.CircularBuffer(batch_size=num_envs,
                                                                  buffer_len=n,
                                                                  shape=joint_rot.shape[1:],
                                                                  dtype=joint_rot.dtype,
                                                                  device=self._device)

        self._disc_hist_dof_vel = circular_buffer.CircularBuffer(batch_size=num_envs,
                                                                buffer_len=n,
                                                                shape=dof_vel.shape[1:],
                                                                dtype=dof_vel.dtype,
                                                                device=self._device)
        
        self._disc_hist_body_pos = circular_buffer.CircularBuffer(batch_size=num_envs,
                                                                 buffer_len=n,
                                                                 shape=body_pos.shape[1:],
                                                                 dtype=body_pos.dtype,
                                                                 device=self._device)

        disc_obs_space = self.get_disc_obs_space()
        disc_obs_dtype = torch_util.numpy_dtype_to_torch(disc_obs_space.dtype)
        self._disc_obs_buf = torch.zeros([num_envs] + list(disc_obs_space.shape), device=self._device, dtype=disc_obs_dtype)
        return

    def _update_misc(self):
        super()._update_misc()
        self._update_disc_hist()
        self._update_task()
        return

    def _update_task(self):
        trigger_mask = self._time_buf.unsqueeze(-1) >= self._proj_trigger_times
        trigger_ids = trigger_mask.nonzero(as_tuple=False)
        if trigger_ids.shape[0] > 0:
            self._launch_projectiles(env_ids=trigger_ids[:, 0], proj_ids=trigger_ids[:, 1])
        return
    
    def _update_disc_hist(self):
        char_id = self._get_char_id()
        root_pos = self._engine.get_root_pos(char_id)
        root_rot = self._engine.get_root_rot(char_id)
        root_vel = self._engine.get_root_vel(char_id)
        root_ang_vel = self._engine.get_root_ang_vel(char_id)
        dof_pos = self._engine.get_dof_pos(char_id)
        dof_vel = self._engine.get_dof_vel(char_id)
        body_pos = self._engine.get_body_pos(char_id)

        self._disc_hist_root_pos.push(root_pos)
        self._disc_hist_root_rot.push(root_rot)
        self._disc_hist_root_vel.push(root_vel)
        self._disc_hist_root_ang_vel.push(root_ang_vel)
        self._disc_hist_dof_vel.push(dof_vel)
        self._disc_hist_body_pos.push(body_pos)
        
        joint_rot = self._kin_char_model.dof_to_rot(dof_pos)
        self._disc_hist_joint_rot.push(joint_rot)
        return
    
    def _update_ref_motion(self):
        if (self._enable_ref_char()):
            super()._update_ref_motion()
        return
    
    def _update_observations(self, env_ids=None):
        super()._update_observations(env_ids)

        if (env_ids is None or len(env_ids) > 0):
            self._update_disc_obs(env_ids)
        return

    def _update_disc_obs(self, env_ids=None):
        root_pos = self._disc_hist_root_pos.get_all()
        root_rot = self._disc_hist_root_rot.get_all()
        root_vel = self._disc_hist_root_vel.get_all()
        root_ang_vel = self._disc_hist_root_ang_vel.get_all()
        joint_rot = self._disc_hist_joint_rot.get_all()
        dof_vel = self._disc_hist_dof_vel.get_all()
        body_pos = self._disc_hist_body_pos.get_all()
        
        if (env_ids is not None):
            root_pos = root_pos[env_ids]
            root_rot = root_rot[env_ids]
            root_vel = root_vel[env_ids]
            root_ang_vel = root_ang_vel[env_ids]
            joint_rot = joint_rot[env_ids]
            dof_vel = dof_vel[env_ids]
            body_pos = body_pos[env_ids]
        
        if (self._track_global_root()):
            ref_root_pos = torch.zeros_like(root_pos[..., -1, :])
            ref_root_rot = torch.zeros_like(root_rot[..., -1, :])
            ref_root_rot[..., -1] = 1
        else:
            ref_root_pos = root_pos[..., -1, :]
            ref_root_rot = root_rot[..., -1, :]
            
        if (self._has_key_bodies()):
            key_pos = body_pos[..., self._key_body_ids, :]
        else:
            key_pos = torch.zeros([0], device=self._device)

        disc_obs = compute_disc_obs(ref_root_pos=ref_root_pos,
                                  ref_root_rot=ref_root_rot,
                                  root_pos=root_pos,
                                  root_rot=root_rot, 
                                  root_vel=root_vel,
                                  root_ang_vel=root_ang_vel,
                                  joint_rot=joint_rot,
                                  dof_vel=dof_vel,
                                  key_pos=key_pos,
                                  global_obs=self._global_obs,
                                  root_height_obs=self._root_height_obs,
                                  dof_vel_obs=self._disc_dof_vel_obs)

        if (env_ids is None):
            self._disc_obs_buf[:] = disc_obs
        else:
            self._disc_obs_buf[env_ids] = disc_obs

        return

    def _compute_ballistic_launch_state(self, target_pos, target_vel, launch_speed):
        n = target_pos.shape[0]
        gravity = self._engine.get_gravity()
        rand_h = (self._proj_h_max - self._proj_h_min) * torch.rand(n, device=self._device) + self._proj_h_min
        rand_dist = (self._proj_dist_max - self._proj_dist_min) * torch.rand(n, device=self._device) + self._proj_dist_min
        travel_time = rand_dist / launch_speed
        dh = target_pos[:, 2] - rand_h
        vel_z = dh / travel_time - 0.5 * gravity[2] * travel_time
        target_pred_pos = target_pos + target_vel * travel_time.unsqueeze(-1)
        rand_theta = 2 * np.pi * torch.rand(n, device=self._device)
        proj_pos = torch.zeros([n, 3], device=self._device, dtype=torch.float)
        proj_pos[:, 0] = target_pred_pos[:, 0] + rand_dist * torch.cos(rand_theta)
        proj_pos[:, 1] = target_pred_pos[:, 1] + rand_dist * torch.sin(rand_theta)
        proj_pos[:, 2] = rand_h
        proj_delta = target_pred_pos - proj_pos
        proj_delta[:, 2] = 0
        proj_dir = torch.nn.functional.normalize(proj_delta, dim=-1)
        proj_vel = launch_speed.unsqueeze(-1) * proj_dir
        proj_vel[:, 2] = vel_z
        return proj_pos, proj_vel

    def _launch_projectiles(self, env_ids, proj_ids):
        n = env_ids.shape[0]
        if n > 0:
            char_id = self._get_char_id()
            char_body_pos = self._engine.get_body_pos(char_id)[env_ids]
            char_body_vel = self._engine.get_body_vel(char_id)[env_ids]
            target_pos = char_body_pos[:, self._proj_target_body_id, :].clone()
            target_pos += self._proj_aim_noise_scale * torch.randn_like(target_pos)
            target_vel = char_body_vel[:, self._proj_target_body_id, :].clone()
            launch_speed = (self._proj_speed_max - self._proj_speed_min) * torch.rand([n], device=self._device) + self._proj_speed_min
            launch_pos, launch_vel = self._compute_ballistic_launch_state(target_pos=target_pos,
                                                                          target_vel=target_vel,
                                                                          launch_speed=launch_speed)
            launch_rot = torch.zeros([n, 4], device=self._device, dtype=torch.float)
            launch_rot[:, 3] = 1.0
            launch_ang_vel = torch.zeros([n, 3], device=self._device, dtype=torch.float)
            for local_proj_id, proj_obj_id in enumerate(self._proj_ids):
                curr_mask = proj_ids == local_proj_id
                if curr_mask.any().item():
                    curr_env_ids = env_ids[curr_mask]
                    self._engine.set_root_pos(curr_env_ids, proj_obj_id, launch_pos[curr_mask])
                    self._engine.set_root_rot(curr_env_ids, proj_obj_id, launch_rot[curr_mask])
                    self._engine.set_root_vel(curr_env_ids, proj_obj_id, launch_vel[curr_mask])
                    self._engine.set_root_ang_vel(curr_env_ids, proj_obj_id, launch_ang_vel[curr_mask])
                    self._prev_proj_vel[curr_env_ids, local_proj_id] = launch_vel[curr_mask]
            rand_dt = self._sample_proj_trigger_dt(n, 1).squeeze(-1)
            self._proj_trigger_times[env_ids, proj_ids] = self._time_buf[env_ids] + rand_dt
        return

    def _update_reward(self):
        # 1. キャラクターIDからルート（ベース）リンクの位置情報を取得
        char_id = self._get_char_id()
        root_pos = self._engine.get_root_pos(char_id) # 形状: [num_envs, 3] (X, Y, Z)
        
        # 2. 現在の「高さ (Z軸)」を取得
        current_heights = root_pos[:, 2]
        
        # 【デバッグ用】環境0（最初の環境）の現在の高さをコンソールにprint表示
        # 毎フレームの大量出力を防ぐため、タイムスタンプ（self._time_buf）や
        # ステップバッファ（self.progress_bufなどがあれば）で頻度を制限するとさらに軽くなります
        #print(f"[Debug Reward] Env 0 Height: {current_heights[0].item():.4f}")

        # 3. 高さを利用した報酬の計算
        # 直立しているとみなすターゲットの高さ（環境やモデルに合わせて調整してください。例: 1.0m）
        target_height = 0.75  
        
        # 高さがターゲットに近い（立っている）ほど高くなる報酬（ガウシアン報酬）
        # 転倒したり、しゃがみ込んだりして高さが離れると報酬が0に近づきます
        height_error = current_heights - target_height
        height_reward = torch.exp(-4.0 * (height_error ** 2))
        
        # 2. ★生存報酬（Alive Bonus）を追加★
        # 転んでリセットされない限り、毎ステップ「0.5」のボーナスを無条件で与える
        # これにより「綺麗に動くこと」以上に「生き残ること」の価値が爆発的に高まります
        alive_bonus = torch.full_like(current_heights, 0.5)
        
        # 3. タスク報酬（高さ＋生存）を合算
        task_reward = height_reward + alive_bonus
        
        # 4. 報酬バッファの更新
        self._reward_buf[:] = task_reward
        
        return


    # def _update_reward(self):
        # return
        
    def _reset_envs(self, env_ids):
        super()._reset_envs(env_ids)
        if len(env_ids) > 0:
            self._reset_disc_hist(env_ids)
            self._reset_projectiles(env_ids)
        return

    def _reset_projectiles(self, env_ids):
        n = env_ids.shape[0]
        reset_rot = torch.zeros([n, 4], device=self._device, dtype=torch.float)
        reset_rot[:, 3] = 1.0
        reset_vel = torch.zeros([n, 3], device=self._device, dtype=torch.float)
        for proj_idx, proj_id in enumerate(self._proj_ids):
            reset_pos = self._build_inactive_proj_pos(n, proj_idx)
            self._engine.set_root_pos(env_ids, proj_id, reset_pos)
            self._engine.set_root_rot(env_ids, proj_id, reset_rot)
            self._engine.set_root_vel(env_ids, proj_id, reset_vel)
            self._engine.set_root_ang_vel(env_ids, proj_id, reset_vel)
            self._prev_proj_vel[env_ids, proj_idx] = reset_vel
        rand_dt = self._sample_proj_trigger_dt(n, self._get_num_projectiles())
        self._proj_trigger_times[env_ids] = self._time_buf[env_ids].unsqueeze(-1) + rand_dt
        return

    def _reset_disc_hist(self, env_ids):
        motion_ids = self._motion_ids[env_ids]
        motion_times0 = self._get_motion_times(env_ids)
        root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel, body_pos = self._fetch_disc_demo_data(motion_ids, motion_times0)
        
        self._disc_hist_root_pos.fill(env_ids, root_pos)
        self._disc_hist_root_rot.fill(env_ids, root_rot)
        self._disc_hist_root_vel.fill(env_ids, root_vel)
        self._disc_hist_root_ang_vel.fill(env_ids, root_ang_vel)
        self._disc_hist_joint_rot.fill(env_ids, joint_rot)
        self._disc_hist_dof_vel.fill(env_ids, dof_vel)
        self._disc_hist_body_pos.fill(env_ids, body_pos)
        return

    
@torch.jit.script
def compute_disc_vel_obs(ref_root_rot, root_vel, root_ang_vel, dof_vel, global_obs, dof_vel_obs):
    # type: (Tensor, Tensor, Tensor, Tensor, bool, bool) -> Tensor

    if (not global_obs):
        heading_inv_rot = torch_util.calc_heading_quat_inv(ref_root_rot)
        heading_inv_rot_expand = heading_inv_rot.unsqueeze(-2)
        heading_inv_rot_expand = heading_inv_rot_expand.repeat((1, root_vel.shape[1], 1))
        heading_inv_rot_flat = heading_inv_rot_expand.reshape((heading_inv_rot_expand.shape[0] * heading_inv_rot_expand.shape[1], 
                                                               heading_inv_rot_expand.shape[2]))
        
        root_vel_obs_flat = torch.reshape(root_vel, [root_vel.shape[0] * root_vel.shape[1], root_vel.shape[2]])
        root_vel_obs_flat = torch_util.quat_rotate(heading_inv_rot_flat, root_vel_obs_flat)
        root_vel_obs = torch.reshape(root_vel_obs_flat, root_vel.shape)
        
        root_ang_vel_obs_flat = torch.reshape(root_ang_vel, [root_ang_vel.shape[0] * root_ang_vel.shape[1], root_ang_vel.shape[2]])
        root_ang_vel_obs_flat = torch_util.quat_rotate(heading_inv_rot_flat, root_ang_vel_obs_flat)
        root_ang_vel_obs = torch.reshape(root_ang_vel_obs_flat, root_ang_vel.shape)
    else:
        root_vel_obs = root_vel
        root_ang_vel_obs = root_ang_vel

    obs = [root_vel_obs, root_ang_vel_obs]

    if (dof_vel_obs):
        obs = obs + [dof_vel]

    obs = torch.cat(obs, dim=-1)

    return obs

@torch.jit.script
def compute_disc_obs(ref_root_pos, ref_root_rot, root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel, key_pos, global_obs, root_height_obs, dof_vel_obs):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, bool, bool, bool) -> Tensor

    pos_obs = deepmimic_env.compute_tar_obs(ref_root_pos=ref_root_pos, 
                                               ref_root_rot=ref_root_rot, 
                                               root_pos=root_pos, 
                                               root_rot=root_rot, 
                                               joint_rot=joint_rot, 
                                               key_pos=key_pos,
                                               global_obs=global_obs, 
                                               root_height_obs=root_height_obs)

    vel_obs = compute_disc_vel_obs(ref_root_rot=ref_root_rot, 
                                  root_vel=root_vel, 
                                  root_ang_vel=root_ang_vel, 
                                  dof_vel=dof_vel,
                                  global_obs=global_obs,
                                  dof_vel_obs=dof_vel_obs)

    disc_obs = torch.cat([pos_obs, vel_obs], dim=-1)
    disc_obs = torch.reshape(disc_obs, [disc_obs.shape[0], -1])

    return disc_obs