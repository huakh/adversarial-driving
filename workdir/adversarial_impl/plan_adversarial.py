# -*- coding: utf-8 -*-
"""
plan_adversarial.py - 修改后的控制器调度模块 v7.0

基于: sim/utils/plan.py
修改内容:
    1. 添加 AdversarialCoach 导入
    2. 在 plan_traj() 方法中添加 AdversarialCoach 的 elif 分支
    3. v6.0: 添加全局碰撞检查 _resolve_collisions()
    4. v7.0: 集成 GlobalSafetyShield + LaneGraph + RoadBoundaryEstimator

注意: 此文件是 sim/utils/plan.py 的副本并进行了修改，
      原文件保持不变！
"""

import numpy as np
import torch
from scipy.spatial.transform import Rotation as SCR
from collections import namedtuple
from sim.utils.agent_controller import constant_headaway
from sim.utils import agent_controller
from collections import defaultdict
from trajdata import AgentType, UnifiedDataset
from trajdata.maps import MapAPI
from trajdata.simulation import SimulationScene
from sim.utils.sim_utils import rt2pose, pose2rt
from sim.utils.agent_controller import IDM, AttackPlanner, ConstantPlanner, UnicyclePlanner
import os
import json

# ===== v7.0: 导入新的模块化架构 =====
from workdir.adversarial_impl.safety_shield import GlobalSafetyShield, CollisionMode
from workdir.adversarial_impl.lane_graph import LaneGraph
from workdir.adversarial_impl.adversarial_controller import AdversarialController
from workdir.adversarial_impl.multi_agent_coordinator import MultiAgentCoordinator, NPCRole
from workdir.adversarial_impl.road_boundary_estimator import RoadBoundaryEstimator


Model = namedtuple('Models', ['model_path', 'controller', 'controller_args'])


class planner:
    """
    vNext: 支持全局碰撞检查 + LaneGraph + SafetyShield 的planner
    """
    
    def __init__(self, plan_list, scene_path=None, dt=0.2, unified_map=None, ground=None):
        self.unified_map = unified_map
        self.ground = ground
        self.PREDICT_STEPS = 20
        self.NUM_NEIGHBORS = 3
        
        self.rectify_angle = 0
        if self.unified_map is not None:
            self.rectify_angle = self.unified_map.rectify_angle
        
        # plan_list: a, b, height, yaw, v, model_path, controller, controller_args: dict
        self.stats, self.route, self.controller, self.ckpts, self.wlhs = {}, {}, {}, {}, {}
        self.dt = dt
        self.ATTACK_FREQ = 3
        
        # v6.0: 追踪对抗控制器
        self.adversarial_agents = []
        
        # v8.12: 追踪上次处理的时间戳，防止重复调用导致状态跳变
        self._last_processed_timestamp = -1.0
        
        # === vNext: 多车协调器 ===
        self._multi_agent_coordinator = MultiAgentCoordinator()
        
        # === vNext: 初始化全局 Safety Shield ===
        self._safety_shield = None
        self._lane_graph = None
        collision_mode_str = "avoid_all"  # 默认值
        
        for iid, args in enumerate(plan_list):
            if args[6] == "UnicyclePlanner":
                self.ckpts[f'agent_{iid}'] = os.path.join(args[5], 'gs.pth')
                with open(os.path.join(args[5], 'wlh.json')) as f:
                    self.wlhs[f'agent_{iid}'] = json.load(f)
                uc_configs = args[7]
                self.controller[f"agent_{iid}"] = UnicyclePlanner(os.path.join(scene_path, f"unicycle_{uc_configs['uc_id']}.pth"), speed=uc_configs['speed'])
                a, b, v, pitchroll, yaw, h = self.controller[f"agent_{iid}"].uc_model.forward(0.0)
                self.stats[f'agent_{iid}'] = torch.tensor([a, b, args[2], yaw, v])
                self.route[f'agent_{iid}'] = None
            else:
                model = Model(*args[5:])
                self.stats[f'agent_{iid}'] = torch.tensor(args[:5])  # a, b, height, yaw, v
                # v8.12: 移除对yaw的rectify_angle修正
                # rectify_angle是用于渲染坐标转换的，不应该修改NPC的内部状态
                # 否则当rectify_angle=π时，NPC会面向相反方向导致运动学异常
                # self.stats[f'agent_{iid}'][3] += self.rectify_angle  # REMOVED
                self.route[f'agent_{iid}'] = None
                self.ckpts[f'agent_{iid}'] = os.path.join(model.model_path, 'gs.pth')
                with open(os.path.join(model.model_path, 'wlh.json')) as f:
                    self.wlhs[f'agent_{iid}'] = json.load(f)
                
                # ===== v2.0: 支持 AdversarialController 控制器加载 =====
                if model.controller == "AdversarialController":
                    # v2.0: 使用新的模块化 AdversarialController
                    self.controller[f'agent_{iid}'] = AdversarialController(**model.controller_args)
                    self.adversarial_agents.append(f'agent_{iid}')
                    if isinstance(model.controller_args, dict):
                        collision_mode_str = model.controller_args.get('collision_mode', 'avoid_all')
                elif model.controller in ("AdversarialCoach",):
                    # 旧版兼容：AdversarialCoach 已弃用，自动转换为 AdversarialController
                    print(f"[planner] Warning: AdversarialCoach is deprecated, using AdversarialController instead")
                    self.controller[f'agent_{iid}'] = AdversarialController(**model.controller_args)
                    self.adversarial_agents.append(f'agent_{iid}')
                else:
                    self.controller[f'agent_{iid}'] = getattr(agent_controller, model.controller)(**model.controller_args)
                
                if model.controller == "AttackPlanner":
                    self.ATTACK_FREQ = model.controller_args["ATTACK_FREQ"]
        
        # === v2.0: 初始化 SafetyShield ===
        if True:  # v2.0模块已直接导入
            collision_mode_map = {
                'avoid_all': CollisionMode.AVOID_ALL,
                'allow_ego_contact': CollisionMode.ALLOW_EGO_CONTACT,
                'allow_all': CollisionMode.ALLOW_ALL
            }
            self._safety_shield = GlobalSafetyShield(
                min_gap=4.5,
                critical_gap=2.0,
                collision_mode=collision_mode_map.get(collision_mode_str, CollisionMode.AVOID_ALL)
            )
            print(f"[planner vNext] GlobalSafetyShield initialized, mode={collision_mode_str}")
        
        # === vNext: 初始化 LaneGraph（懒加载）===
        self._init_lane_graph()

    def _init_lane_graph(self):
        """v2.0: 初始化LaneGraph并注入到AdversarialController"""
        # 初始化道路边界估计器 (无HD地图时使用)
        self._boundary_estimator = RoadBoundaryEstimator()
        
        if self.unified_map is None:
            print("[planner vNext] No unified_map, will use RoadBoundaryEstimator")
            self._init_boundary_estimator_from_agents()
            return
        
        try:
            self._lane_graph = LaneGraph(self.unified_map)
            print("[planner vNext] LaneGraph initialized")
            
            # 注入到所有AdversarialCoach和AdversarialController
            for agent_id in self.adversarial_agents:
                controller = self.controller.get(agent_id)
                if hasattr(controller, 'set_lane_graph'):
                    controller.set_lane_graph(self._lane_graph)
                    print(f"[planner vNext] LaneGraph injected to {agent_id}")
        except Exception as e:
            print(f"[planner vNext] Warning: Failed to init LaneGraph: {e}")
            self._lane_graph = None
            # 回退到边界估计器
            self._init_boundary_estimator_from_agents()
        
        # vNext: 初始化护盾动作日志
        self._shield_action_log = []
    
    def _init_boundary_estimator_from_agents(self):
        """
        从agent初始位置初始化道路边界估计器
        
        当无HD地图时，使用agent的初始位置来估计道路边界
        注意: 实际初始化将在第一次plan_traj时完成，此时有ego状态
        """
        self._boundary_estimator_initialized = False
        
        # 注入到所有AdversarialController (实际初始化稍后进行)
        for agent_id in self.adversarial_agents:
            controller = self.controller.get(agent_id)
            if hasattr(controller, 'set_boundary_estimator'):
                controller.set_boundary_estimator(self._boundary_estimator)
                print(f"[planner v7.0] BoundaryEstimator injected to {agent_id}")
    
    def _update_boundary_estimator(self, ego_state):
        """
        使用实际的ego状态更新边界估计器
        
        在第一次plan_traj时调用，此时有正确的ego位置
        """
        if self._boundary_estimator is None:
            return
        
        if hasattr(self, '_boundary_estimator_initialized') and self._boundary_estimator_initialized:
            return
        
        # 收集NPC初始状态
        npc_states = {}
        for agent_id in self.adversarial_agents:
            if agent_id in self.stats:
                state = self.stats[agent_id]
                # stats格式: [a, b, height, yaw, v]
                npc_states[agent_id] = np.array([
                    state[0].item() if hasattr(state[0], 'item') else float(state[0]),
                    state[1].item() if hasattr(state[1], 'item') else float(state[1]),
                    state[3].item() if hasattr(state[3], 'item') else float(state[3]),  # yaw
                    state[4].item() if hasattr(state[4], 'item') else float(state[4])   # v
                ])
        
        if npc_states:
            # 转换ego_state为numpy
            ego_np = ego_state.numpy() if hasattr(ego_state, 'numpy') else np.array(ego_state)
            self._boundary_estimator.initialize_from_scene(ego_np, npc_states)
            self._boundary_estimator_initialized = True
            print(f"[planner v7.0] BoundaryEstimator initialized with ego at ({ego_np[0]:.2f}, {ego_np[1]:.2f})")
    
    def _log_shield_action(self, action, timestamp: float):
        """
        vNext: 记录护盾动作到日志
        
        Args:
            action: ShieldAction 实例
            timestamp: 当前时间戳
        """
        log_entry = {
            'timestamp': timestamp,
            'agent_id': action.agent_id,
            'action_type': action.action_type,
            'reason': action.reason,
            'original_pos': action.original_state[:2].tolist() if hasattr(action.original_state, 'tolist') else list(action.original_state[:2]),
            'modified_pos': action.modified_state[:2].tolist() if hasattr(action.modified_state, 'tolist') else list(action.modified_state[:2])
        }
        
        if not hasattr(self, '_shield_action_log'):
            self._shield_action_log = []
        
        self._shield_action_log.append(log_entry)
    
    def get_shield_action_log(self):
        """获取护盾动作日志（用于保存）"""
        if not hasattr(self, '_shield_action_log'):
            return []
        return self._shield_action_log

    def update_ground(self, ground):
        self.ground = ground

    def update_agent_route(self):
        assert self.unified_map is not None, "Map shouldn't be None to forecast agent path"
        for iid, stat in self.stats.items():
            path = self.unified_map.get_route(stat)
            if path is None:
                print("path not found at ", self.stats)
            if path is not None:
                self.route[iid] = torch.from_numpy(np.hstack([path[:, :2], path[:, -1:]]))

    def ground_height(self, u, v):
        cam_poses, cam_height, _ = self.ground
        # 保持 numpy array，避免类型混用
        cam_dist = np.sqrt(
            (cam_poses[:-1, 0, 3] - u) ** 2 + (cam_poses[:-1, 2, 3] - v) ** 2
        )
        nearest_cam_idx = np.argmin(cam_dist, axis=0)
        nearest_c2w = cam_poses[nearest_cam_idx]
        
        nearest_w2c = np.linalg.inv(nearest_c2w)
        uv_local = nearest_w2c[:3, :3] @ np.array([u, 0, v]) + nearest_w2c[:3, 3]
        uv_local[1] = 0
        uv_world = nearest_c2w[:3, :3] @ uv_local + nearest_c2w[:3, 3]
        
        return uv_world[1] + cam_height

    # ===== v8.2: IDM运动学校正 =====
    
    def _correct_idm_kinematics(self, current_state, idm_output, dt):
        """
        v8.2: 校正IDM输出以符合HUGSIM运动学
        
        问题：IDM使用线性插值向路径点移动，导致车辆"平移"
        修复：使用IDM计算的速度，但用HUGSIM运动学更新位置
        
        HUGSIM运动学：
        - a = a - v * sin(yaw) * dt
        - b = b + v * cos(yaw) * dt
        
        Args:
            current_state: [a, b, yaw, v] 当前状态
            idm_output: IDM计算的下一状态（位置可能有问题）
            dt: 时间步长
        
        Returns:
            校正后的状态 [a, b, yaw, v]
        """
        import torch
        
        # 提取当前状态
        if isinstance(current_state, torch.Tensor):
            a, b, yaw, v = current_state[0].item(), current_state[1].item(), current_state[2].item(), current_state[3].item()
        else:
            a, b, yaw, v = current_state[0], current_state[1], current_state[2], current_state[3]
        
        # 提取IDM计算的新速度和朝向
        if isinstance(idm_output, torch.Tensor):
            new_yaw = idm_output[2].item()
            new_v = idm_output[3].item()
        else:
            new_yaw = idm_output[2]
            new_v = idm_output[3]
        
        # 使用平均速度和朝向进行运动学更新
        avg_v = (v + new_v) / 2
        avg_yaw = (yaw + new_yaw) / 2
        
        # HUGSIM运动学: a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
        new_a = a - avg_v * np.sin(avg_yaw) * dt
        new_b = b + avg_v * np.cos(avg_yaw) * dt
        
        # 返回校正后的状态
        if isinstance(idm_output, torch.Tensor):
            corrected = idm_output.clone()
            corrected[0] = new_a
            corrected[1] = new_b
            return corrected
        else:
            return np.array([new_a, new_b, new_yaw, new_v])
    
    # ===== v6.0: 全局碰撞检查 =====
    
    def _predict_trajectory(self, state, horizon_steps: int = 10, yaw_rate: float = 0.0) -> list:
        """
        v8.9: 预测车辆未来轨迹（支持航向变化）
        
        Args:
            state: [a, b, height, yaw, v] 车辆状态
            horizon_steps: 预测步数
            yaw_rate: 航向变化率 (rad/s)，用于转弯时的轨迹预测
        
        Returns:
            list of (a, b, t) 预测位置序列
        """
        # v8.9: 安全处理状态索引
        if len(state) >= 5:
            a, b, yaw, v = state[0].item(), state[1].item(), state[3].item(), state[4].item()
        else:
            a, b, yaw, v = state[0].item(), state[1].item(), state[2].item(), state[3].item()
        
        trajectory = [(a, b, 0)]  # 当前位置
        
        for step in range(1, horizon_steps + 1):
            t = step * self.dt
            # v8.9: 考虑航向变化
            yaw = yaw + yaw_rate * self.dt
            # HUGSIM运动学: a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
            a = a - v * np.sin(yaw) * self.dt
            b = b + v * np.cos(yaw) * self.dt
            trajectory.append((a, b, t))
        
        return trajectory
    
    def _trajectories_will_collide(self, traj_i: list, traj_j: list, collision_dist: float = 3.0) -> tuple:
        """
        v8.8: 检查两条轨迹是否会在同一时间交叉
        
        Args:
            traj_i, traj_j: 轨迹序列 [(a, b, t), ...]
            collision_dist: 碰撞距离阈值
        
        Returns:
            (will_collide, collision_time_step, min_distance)
        """
        min_dist = float('inf')
        collision_step = -1
        
        # 检查每个时间步的位置
        for step in range(min(len(traj_i), len(traj_j))):
            ai, bi, ti = traj_i[step]
            aj, bj, tj = traj_j[step]
            
            dist = np.sqrt((ai - aj)**2 + (bi - bj)**2)
            if dist < min_dist:
                min_dist = dist
                collision_step = step
        
        will_collide = min_dist < collision_dist
        return will_collide, collision_step, min_dist
    
    def _final_npc_collision_check(self, timestamp=0.0):
        """
        v8.17: 基于轨迹预测的NPC碰撞检查
        
        修复: 
        1. 第0帧跳过，保持配置的初始布局
        2. 只通过速度调整来避免碰撞
        """
        # v8.17: 第0帧跳过
        if timestamp < 0.1:
            return
        
        COLLISION_DIST = 3.5  # 碰撞距离阈值
        PREDICTION_STEPS = 15  # 预测15步
        MIN_SPEED = 2.0
        
        npc_ids = [iid for iid in self.stats.keys() if iid != 'ego']
        if len(npc_ids) < 2:
            return
        
        # 预测所有NPC的轨迹
        trajectories = {}
        for npc_id in npc_ids:
            trajectories[npc_id] = self._predict_trajectory(self.stats[npc_id], PREDICTION_STEPS)
        
        # 检查每对NPC的轨迹是否会碰撞
        for i in range(len(npc_ids)):
            for j in range(i + 1, len(npc_ids)):
                id_i, id_j = npc_ids[i], npc_ids[j]
                traj_i = trajectories[id_i]
                traj_j = trajectories[id_j]
                
                will_collide, collision_step, min_dist = self._trajectories_will_collide(
                    traj_i, traj_j, COLLISION_DIST
                )
                
                if will_collide:
                    stat_i = self.stats[id_i]
                    stat_j = self.stats[id_j]
                    
                    # v8.10: 只通过速度调整避免碰撞，禁止直接修改位置
                    # 根据碰撞紧迫度调整减速幅度
                    urgency = max(0.3, 1.0 - collision_step / PREDICTION_STEPS)
                    
                    # 判断谁在后面（后车减速）
                    b_i = stat_i[1].item()
                    b_j = stat_j[1].item()
                    
                    if b_i < b_j:  # i在j后面，i减速
                        speed_factor = max(0.5, 1.0 - urgency * 0.5)
                        new_speed = max(MIN_SPEED, stat_i[4].item() * speed_factor)
                        self.stats[id_i][4] = new_speed
                    else:  # j在i后面，j减速
                        speed_factor = max(0.5, 1.0 - urgency * 0.5)
                        new_speed = max(MIN_SPEED, stat_j[4].item() * speed_factor)
                        self.stats[id_j][4] = new_speed
                    
                    print(f"[v8.10] NPC collision avoidance: {id_i} <-> {id_j}, "
                          f"step={collision_step}, min_dist={min_dist:.2f}m, urgency={urgency:.2f}")
    
    def _final_ego_collision_check(self, ego_stats, timestamp=0.0):
        """
        v8.17: 最终NPC-Ego碰撞检查
        
        修复: 第0帧不应修改NPC位置，否则会破坏配置的初始布局
        """
        # v8.17: 第0帧跳过位置修改，保持配置的初始布局
        if timestamp < 0.1:
            return
        
        # 安全距离：必须大于两车对角线半径之和（约3.8m），使用5.0m确保安全
        SAFETY_DIST = 5.0
        MIN_SPEED = 2.0
        
        # 获取Ego状态
        if len(ego_stats) >= 5:
            ego_a, ego_b = ego_stats[0].item(), ego_stats[1].item()
        else:
            ego_a, ego_b = ego_stats[0].item(), ego_stats[1].item()
        
        for iid, stat in self.stats.items():
            npc_a, npc_b = stat[0].item(), stat[1].item()
            
            # 计算NPC与Ego的距离
            da = npc_a - ego_a
            db = npc_b - ego_b
            dist = np.sqrt(da**2 + db**2)
            
            if dist < SAFETY_DIST and dist > 0.1:
                # 距离过近，需要强制推开
                # 计算远离Ego的方向
                da_unit = da / dist
                db_unit = db / dist
                
                # 计算需要移动的距离
                push_dist = (SAFETY_DIST - dist) * 0.5  # 移动一半距离
                push_dist = min(push_dist, 1.0)  # 限制单帧最大推移1m
                
                # 更新NPC位置
                new_a = npc_a + da_unit * push_dist
                new_b = npc_b + db_unit * push_dist
                
                self.stats[iid][0] = new_a
                self.stats[iid][1] = new_b
                
                # 同时减速
                current_speed = stat[4].item()
                self.stats[iid][4] = max(MIN_SPEED, current_speed * 0.3)
                
                print(f"[v8.13] Ego collision prevention: {iid} pushed from {dist:.2f}m to {dist + push_dist:.2f}m")
    
    def _final_road_boundary_check(self, timestamp=0.0):
        """
        v8.17: 最终道路边界检查
        
        修复: 
        1. 第0帧不应修改NPC位置，否则会破坏配置的初始布局
        2. 如果NPC距离道路非常远(>10m)，这通常表示坐标系统不匹配
        """
        if self._lane_graph is None or len(self._lane_graph.nodes) == 0:
            return
        
        # v8.17: 第0帧跳过位置修改，保持配置的初始布局
        if timestamp < 0.1:
            return
        
        # 硬约束：最大允许偏离车道中心的距离
        MAX_ALLOWED_DEVIATION = 2.0  # 硬边界！
        # v8.16: 如果偏离超过此值，认为是坐标系统问题，不进行修正
        COORDINATE_MISMATCH_THRESHOLD = 10.0
        
        for iid, stat in self.stats.items():
            npc_a, npc_b = stat[0].item(), stat[1].item()
            local_pos = np.array([npc_a, npc_b])
            
            # 查询到道路的距离
            lane_dist = self._lane_graph.get_distance_to_lane_local(local_pos)
            
            if lane_dist is None:
                continue
            
            # v8.16: 如果距离过大，可能是坐标系统不匹配，跳过修正
            if lane_dist > COORDINATE_MISMATCH_THRESHOLD:
                print(f"[v8.16] Warning: {iid} is {lane_dist:.2f}m from road - likely coordinate mismatch, skipping boundary enforcement")
                continue
            
            if lane_dist > MAX_ALLOWED_DEVIATION:
                # 轻微越界，需要拉回
                nearest_point = self._lane_graph.get_nearest_lane_point_local(local_pos)
                
                if nearest_point is not None:
                    # 计算拉回向量
                    da = nearest_point[0] - npc_a
                    db = nearest_point[1] - npc_b
                    pull_dist = np.sqrt(da**2 + db**2)
                    
                    if pull_dist > 0.1:
                        # 将NPC拉回到距离车道中心MAX_ALLOWED_DEVIATION的位置
                        target_dist = pull_dist - MAX_ALLOWED_DEVIATION
                        if target_dist > 0:
                            scale = target_dist / pull_dist
                            new_a = npc_a + da * scale
                            new_b = npc_b + db * scale
                            
                            self.stats[iid][0] = new_a
                            self.stats[iid][1] = new_b
                            
                            print(f"[v8.16] Road boundary enforcement: {iid} pulled back from {lane_dist:.2f}m to {MAX_ALLOWED_DEVIATION:.2f}m off road")
    
    def _get_priority(self, agent_id: str, phase: str) -> int:
        """获取优先级（ENGAGE > APPROACH > FOLLOW）"""
        priority_map = {"engage": 3, "approach": 2, "follow": 1}
        return priority_map.get(phase, 0)
    
    def _resolve_collisions(self, proposals: dict, phases: dict, current_states: dict) -> dict:
        """
        全局碰撞检查（vNext增强版：优先使用GlobalSafetyShield）
        
        proposals: {agent_id: next_state}
        phases: {agent_id: phase_string}
        current_states: {agent_id: current_state}
        """
        # v2.0: 优先使用GlobalSafetyShield
        if self._safety_shield is not None:
            try:
                # 转换为numpy格式
                proposals_np = {}
                current_np = {}
                for k, v in proposals.items():
                    if isinstance(v, torch.Tensor):
                        proposals_np[k] = v.detach().cpu().numpy()
                    else:
                        proposals_np[k] = np.array(v)
                
                for k, v in current_states.items():
                    if isinstance(v, torch.Tensor):
                        current_np[k] = v.detach().cpu().numpy()
                    else:
                        current_np[k] = np.array(v)
                
                # 使用增强版Shield（带地图边界检查）
                if self._lane_graph is not None:
                    resolved_np = self._safety_shield.resolve_with_boundary(
                        proposals=proposals_np,
                        current_states=current_np,
                        phases=phases,
                        lane_graph=self._lane_graph,
                        ego_id='ego'
                    )
                else:
                    resolved_np = self._safety_shield.resolve(
                        proposals=proposals_np,
                        current_states=current_np,
                        phases=phases,
                        ego_id='ego'
                    )
                
                # 转回tensor
                return {k: torch.tensor(v, dtype=torch.float32) for k, v in resolved_np.items()}
            except Exception as e:
                # SafetyShield失败，退化到简单方法
                pass
        
        # v8.8: 基于轨迹预测的碰撞检查（而非简单距离）
        agent_ids = list(proposals.keys())
        n = len(agent_ids)
        
        if n < 2:
            return proposals
        
        safe_proposals = {k: v.clone() if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float32) 
                         for k, v in proposals.items()}
        
        COLLISION_DIST = 3.5  # 碰撞距离阈值
        PREDICTION_STEPS = 10  # 预测10步
        MIN_SAFE_SPEED = 1.0
        
        # 预测每个agent的轨迹
        # v8.9: 修复状态索引 - proposals格式是[a, b, yaw, v]（4元素）
        def predict_traj(state, steps):
            # proposals中的状态是4元素: [a, b, yaw, v]
            if len(state) >= 5:
                # 5元素状态: [a, b, height, yaw, v]
                a, b, yaw, v = state[0].item(), state[1].item(), state[3].item(), state[4].item()
            else:
                # 4元素状态: [a, b, yaw, v]
                a, b, yaw, v = state[0].item(), state[1].item(), state[2].item(), state[3].item()
            traj = [(a, b)]
            for _ in range(steps):
                a = a - v * np.sin(yaw) * self.dt
                b = b + v * np.cos(yaw) * self.dt
                traj.append((a, b))
            return traj
        
        trajectories = {aid: predict_traj(safe_proposals[aid], PREDICTION_STEPS) for aid in agent_ids}
        
        for i in range(n):
            for j in range(i + 1, n):
                id_i, id_j = agent_ids[i], agent_ids[j]
                traj_i, traj_j = trajectories[id_i], trajectories[id_j]
                
                # 检查轨迹是否会在同一时刻交叉
                min_dist = float('inf')
                collision_step = -1
                for step in range(min(len(traj_i), len(traj_j))):
                    dist = np.sqrt((traj_i[step][0] - traj_j[step][0])**2 + 
                                   (traj_i[step][1] - traj_j[step][1])**2)
                    if dist < min_dist:
                        min_dist = dist
                        collision_step = step
                
                # v8.10: 只有轨迹会交叉时才需要避让
                # 修复: 禁止直接修改位置（会导致平移现象），只通过速度调整
                if min_dist < COLLISION_DIST:
                    pri_i = self._get_priority(id_i, phases.get(id_i, "follow"))
                    pri_j = self._get_priority(id_j, phases.get(id_j, "follow"))
                    
                    if pri_i > pri_j:
                        loser = id_j
                    elif pri_j > pri_i:
                        loser = id_i
                    else:
                        loser = id_i if safe_proposals[id_i][3].item() > safe_proposals[id_j][3].item() else id_j
                    
                    prop = safe_proposals[loser]
                    other = safe_proposals[id_i if loser == id_j else id_j]
                    
                    # 紧迫度：碰撞越近越紧迫
                    urgency = max(0.3, 1.0 - collision_step / PREDICTION_STEPS)
                    
                    # v8.10: 只通过速度调整避免碰撞，禁止横向位置修改
                    # 后车减速是最可靠的避碰策略
                    if prop[1].item() < other[1].item():  # loser在后面
                        speed_factor = max(0.5, 1.0 - urgency * 0.5)
                        safe_proposals[loser][3] = max(MIN_SAFE_SPEED, prop[3].item() * speed_factor)
                    else:
                        # loser在前面，让它保持速度不变，让后车自然拉开距离
                        pass
        
        return safe_proposals

    def plan_traj(self, t, ego_stats):
        # v8.12: 防止重复调用导致状态跳变
        # Gym环境包装器可能多次调用reset()，每次都会触发plan_traj
        # 如果同一时间戳已处理过，直接返回缓存的结果
        if t == self._last_processed_timestamp and hasattr(self, '_last_b2ws'):
            return self._last_b2ws
        self._last_processed_timestamp = t
        
        # v7.0: 初始化边界估计器(使用实际ego状态)
        if self._lane_graph is None and self._boundary_estimator is not None:
            self._update_boundary_estimator(ego_stats)
        
        all_stats = [ego_stats]
        for iid, stat in self.stats.items():
            all_stats.append(stat[[0, 1, 3, 4]])  # a, b, yaw, v
        all_stats = torch.stack(all_stats, dim=0)
        future_states = constant_headaway(all_stats, num_steps=self.PREDICT_STEPS, dt=self.dt)

        # v6.3: 收集所有控制器的proposals和phase（统一全局护盾）
        proposals = {}
        phases = {}
        current_states = {}
        controller_map = {}
        
        # === vNext: 多车协调 - 分配角色 ===
        if len(self.adversarial_agents) >= 2:
            # 收集所有对抗NPC的状态
            adv_npc_states = {}
            for agent_id in self.adversarial_agents:
                if agent_id in self.stats:
                    stat = self.stats[agent_id]
                    adv_npc_states[agent_id] = stat[[0, 1, 3, 4]].numpy()  # [a, b, yaw, v]
            
            # 使用协调器分配角色
            if adv_npc_states:
                ego_np = ego_stats.numpy() if hasattr(ego_stats, 'numpy') else np.array(ego_stats)
                ego_future_np = future_states[0].numpy() if hasattr(future_states[0], 'numpy') else np.array(future_states[0])
                
                coordination_plan = self._multi_agent_coordinator.coordinate(
                    npc_states=adv_npc_states,
                    ego_state=ego_np,
                    ego_prediction=ego_future_np,
                    lane_graph=self._lane_graph
                )
                
                # 将角色和空间约束分配给各个控制器
                for agent_id, role in coordination_plan.role_assignments.items():
                    if agent_id in self.controller:
                        controller = self.controller[agent_id]
                        if hasattr(controller, 'set_role'):
                            controller.set_role(role)
                            if t < 1.0:  # 只在开始时打印
                                print(f"[MultiAgent] {agent_id} assigned role: {role.value}")
                        
                        # v8.2: 传递空间约束
                        if hasattr(controller, 'set_spatial_constraint'):
                            constraint = self._multi_agent_coordinator.get_spatial_constraint(agent_id)
                            if constraint:
                                controller.set_spatial_constraint(constraint)
        
        b2ws = {}
        for iid, stat in self.stats.items():
            # find closet neighbors
            curr_xy_agents = all_stats[:, :2]
            distance_agents = torch.norm(curr_xy_agents - stat[:2], dim=-1)
            neighbor_idx = torch.argsort(distance_agents)[1:self.NUM_NEIGHBORS + 1]
            neighbors = future_states[neighbor_idx]

            controller = self.controller[iid]
            controller_map[iid] = controller
            if type(controller) is IDM:
                next_xyrv = controller.update(state=stat[[0, 1, 3, 4]], path=self.route[iid], dt=self.dt,
                                              neighbors=neighbors)
                # v8.2: 修复IDM运动学问题 - IDM使用线性插值，需要校正为HUGSIM运动学
                next_xyrv = self._correct_idm_kinematics(stat[[0, 1, 3, 4]], next_xyrv, self.dt)
            elif type(controller) is AttackPlanner:
                safe_neighbors = neighbors[1:, ...]
                next_xyrv = controller.update(state=stat[[0, 1, 3, 4]], unified_map=self.unified_map, dt=0.1,
                                              neighbors=safe_neighbors, attacked_states=future_states[0],
                                              new_plan=((t // self.dt) % self.ATTACK_FREQ == 0))
            elif type(controller) is ConstantPlanner:
                next_xyrv = controller.update(state=stat[[0, 1, 3, 4]], dt=self.dt)
            elif type(controller) is UnicyclePlanner:
                next_xyrv = controller.update(dt=self.dt)
            # ===== v2.0: AdversarialController 分支 =====
            elif isinstance(controller, AdversarialController):
                # v2.0: 使用新的模块化 AdversarialController
                next_xyrv = controller.update(
                    state=stat[[0, 1, 3, 4]],      # [a, b, yaw, v]
                    dt=self.dt,
                    ego_state=ego_stats,           # Ego当前状态
                    ego_future=future_states[0],   # Ego预测轨迹
                    neighbors=neighbors,           # 邻居轨迹
                    timestamp=t,                   # 当前时间戳
                    path=self.route[iid],          # 路径（如果有）
                    unified_map=self.unified_map   # 地图（如果有）
                )
                
                phases[iid] = controller.get_phase()
            else:
                raise NotImplementedError(f"Unknown controller type: {type(controller)}")
            
            proposals[iid] = next_xyrv.float()
            current_states[iid] = stat[[0, 1, 3, 4]].clone()
            if iid not in phases:
                phases[iid] = "follow"
        
        # v8.13: 将Ego状态加入proposals，使SafetyShield能检测NPC-Ego碰撞
        # 之前的bug: Ego不在proposals中，导致NPC与Ego的碰撞检测完全失效
        ego_state = ego_stats[[0, 1, 3, 4]] if len(ego_stats) >= 5 else ego_stats[:4]
        proposals['ego'] = ego_state.float()
        current_states['ego'] = ego_state.clone()
        phases['ego'] = 'ego'  # ego最高优先级
        
        # v6.3: 全局护盾（所有车辆）
        resolved_proposals = self._resolve_collisions(
            proposals,
            phases,
            current_states
        )
        
        # v8.13: 移除ego的resolved状态（ego不由此控制）
        if 'ego' in resolved_proposals:
            del resolved_proposals['ego']

        # === vNext: 记录护盾动作日志 ===
        shield_actions = []
        if self._safety_shield is not None and hasattr(self._safety_shield, 'get_actions'):
            shield_actions = self._safety_shield.get_actions()
            for action in shield_actions:
                self._log_shield_action(action, t)

        # 写回状态，并通知护盾动作
        for iid, resolved_xyrv in resolved_proposals.items():
            stat = self.stats[iid]
            next_stat = torch.zeros_like(stat)
            next_stat[[0, 1, 3, 4]] = resolved_xyrv.float()
            next_stat[2] = stat[2]
            
            # v8.13: 全局速度保护 - 符合需求11，禁止停车阻挡
            MIN_GLOBAL_SPEED = 2.0  # 统一最小速度
            if next_stat[4] < MIN_GLOBAL_SPEED:
                next_stat[4] = MIN_GLOBAL_SPEED
            
            # v8.13: 加速度限制 - 防止不合理的速度跳变
            # 正常车辆加速度范围约±3m/s²，紧急情况最大±5m/s²
            MAX_ACCELERATION = 5.0  # m/s²
            current_v = stat[4].item()
            next_v = next_stat[4].item()
            acceleration = (next_v - current_v) / self.dt
            if abs(acceleration) > MAX_ACCELERATION:
                # 限制加速度
                clamped_accel = np.sign(acceleration) * MAX_ACCELERATION
                next_stat[4] = current_v + clamped_accel * self.dt
                next_v = next_stat[4].item()
            
            # v8.13: 运动学约束 - 确保位置更新符合HUGSIM运动学
            # HUGSIM: a = a - v*sin(yaw)*dt, b = b + v*cos(yaw)*dt
            current_a, current_b = stat[0].item(), stat[1].item()
            next_a, next_b = next_stat[0].item(), next_stat[1].item()
            current_yaw = stat[3].item()
            next_yaw = next_stat[3].item()
            
            # 计算实际位移
            da_actual = next_a - current_a
            db_actual = next_b - current_b
            position_jump = np.sqrt(da_actual**2 + db_actual**2)
            
            # 计算理论位移（基于平均速度和yaw）
            avg_v = (current_v + next_v) / 2
            avg_yaw = (current_yaw + next_yaw) / 2
            da_theory = -avg_v * np.sin(avg_yaw) * self.dt
            db_theory = avg_v * np.cos(avg_yaw) * self.dt
            
            # v8.13: 检查位移是否与运动学一致
            # 如果位移过大或方向明显错误，使用运动学公式修正
            MAX_POSITION_JUMP = 4.0  # 最大允许位移 (16m/s * 0.25s = 4m)
            
            if position_jump > MAX_POSITION_JUMP:
                # 极端跳跃：强制使用运动学
                next_stat[0] = current_a + da_theory
                next_stat[1] = current_b + db_theory
            elif position_jump > 0.1:
                # 检查方向一致性（只在有明显位移时检查）
                # 如果实际位移方向与理论方向差异过大，混合修正
                da_sign_match = (da_actual * da_theory >= 0) if abs(da_theory) > 0.05 else True
                db_sign_match = (db_actual * db_theory >= 0) if abs(db_theory) > 0.05 else True
                
                if not da_sign_match or not db_sign_match:
                    # 方向不一致：使用80%理论 + 20%实际的混合
                    blend_factor = 0.8
                    next_stat[0] = current_a + blend_factor * da_theory + (1 - blend_factor) * da_actual
                    next_stat[1] = current_b + blend_factor * db_theory + (1 - blend_factor) * db_actual
            
            self.stats[iid] = next_stat

            # 护盾修正提示
            orig = proposals[iid]
            diff = torch.norm((resolved_xyrv - orig)[:2])
            controller = controller_map.get(iid)
            if diff > 1e-3 and hasattr(controller, 'notify_shield_action'):
                # v8.4: 找到对应的action类型（默认为减速，不是冻结）
                action_type = "slow_down"
                for action in shield_actions:
                    if action.agent_id == iid:
                        action_type = action.action_type
                        break
                controller.notify_shield_action(action_type, timestamp=t)
        
        # v8.17: 最终NPC-NPC碰撞检查（传入timestamp避免修改初始位置）
        self._final_npc_collision_check(timestamp=t)
        
        # v8.17: 最终NPC-Ego碰撞检查（传入timestamp避免修改初始位置）
        self._final_ego_collision_check(ego_stats, timestamp=t)
        
        # v8.17: 最终道路边界检查（传入timestamp避免修改初始位置）
        self._final_road_boundary_check(timestamp=t)
        
        # 计算b2ws用于渲染
        for iid, stat in self.stats.items():
            controller = self.controller[iid]
            next_stat = stat
            
            b2w = np.eye(4)
            h = self.ground_height(next_stat[0].numpy(), next_stat[1].numpy())
            if type(controller) is UnicyclePlanner:
                b2w[:3, :3] = SCR.from_euler('y', [-stat[3]]).as_matrix()
                b2w[:3, 3] = np.array([next_stat[0], h + stat[2], next_stat[1]])
            else:
                # v8.12: 移除rectify_angle，与状态初始化保持一致
                # 原代码在状态初始化时加了rectify_angle，渲染时又减去，形成双重修正
                # 现在状态初始化不再加rectify_angle，渲染时也不需要减
                b2w[:3, :3] = SCR.from_euler('y', [-stat[3] - np.pi / 2]).as_matrix()
                b2w[:3, 3] = np.array([next_stat[0], h + stat[2], next_stat[1]])
            b2ws[iid] = torch.tensor(b2w).float().cuda()

        # v8.12: 缓存结果，防止重复调用时重新计算
        self._last_b2ws = [b2ws, {}]
        return self._last_b2ws


class CachedUnifiedMap:
    """
    vNext: 从缓存直接加载地图，不需要完整nuScenes数据库
    
    解决问题: UnifiedDataset需要原始nuScenes元数据(v1.0-trainval)，
             但map_cache已包含处理过的地图数据，可以直接使用。
    """
    
    def __init__(self, cache_path, version, scene_name):
        """
        Args:
            cache_path: 地图缓存根目录 (如 assets/map_cache/nusc_map_cache)
            version: 数据集版本名 (如 nusc_trainval)
            scene_name: 场景名称 (如 scene-0167)
        """
        import dill
        import pandas as pd
        
        self.cache_path = cache_path
        self.version = version
        self.scene_name = scene_name
        
        # 从缓存加载场景元数据
        scene_cache_path = os.path.join(cache_path, version, scene_name)
        metadata_path = os.path.join(scene_cache_path, 'scene_metadata_dt0.10.dill')
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Scene metadata not found: {metadata_path}")
        
        with open(metadata_path, 'rb') as f:
            self.scene_meta = dill.load(f)
        
        self.location = self.scene_meta.location
        print(f"[CachedUnifiedMap] Loaded scene {scene_name} at location {self.location}")
        
        # 加载agent数据获取ego起始位姿
        agent_data_path = os.path.join(scene_cache_path, 'agent_data_dt0.10.feather')
        if os.path.exists(agent_data_path):
            agent_df = pd.read_feather(agent_data_path)
            # 获取ego在timestep 0的状态
            ego_data = agent_df[(agent_df['agent_id'] == 'ego') & (agent_df['scene_ts'] == 0)]
            if len(ego_data) > 0:
                x_val = ego_data['x'].values[0]
                y_val = ego_data['y'].values[0]
                heading_val = ego_data['heading'].values[0]
            else:
                # 降级: 使用第一个timestep
                ego_data = agent_df[agent_df['agent_id'] == 'ego'].iloc[0]
                x_val = ego_data['x']
                y_val = ego_data['y']
                heading_val = ego_data['heading']
            
            # 确保转换为float类型（feather可能存储为字符串）
            self.ego_start_pos = np.array([float(x_val), float(y_val)], dtype=np.float64)
            self.ego_start_yaw = float(heading_val)
        else:
            raise FileNotFoundError(f"Agent data not found: {agent_data_path}")
        
        # v8.15: 保存原始yaw和修正后yaw
        # 坐标转换应使用修正后的yaw（因为NPC位置是在GUI中基于修正后yaw设置的）
        self.ego_start_yaw_original = float(self.ego_start_yaw)
        
        # 初始化MapAPI（需要Path对象，MapAPI会自动添加version子目录）
        from pathlib import Path
        map_cache_path = Path(cache_path)
        self.map_api = MapAPI(map_cache_path)
        self.vector_map = self.map_api.get_map(f"{version}:{self.location}")
        
        # rectify_angle仅用于渲染坐标转换，不应用于LaneGraph
        self.rectify_angle = 0
        if self.ego_start_yaw < 0:
            self.ego_start_yaw += np.pi
            self.rectify_angle = np.pi
        self.PATH_LENGTH = 100
        
        print(f"[CachedUnifiedMap] Ego start: pos={self.ego_start_pos}, yaw={self.ego_start_yaw:.3f} (original={self.ego_start_yaw_original:.3f})")

    def xyzr_local2world(self, stat):
        """将局部坐标转换为世界坐标
        
        v8.18: 使用原始yaw进行坐标转换
        原因: NPC的本地坐标(a,b)是基于原始坐标系定义的
        """
        # 确保输入是numpy数组
        if hasattr(stat, 'numpy'):
            stat = stat.numpy()
        stat = np.asarray(stat, dtype=np.float64)
        
        # v8.18: 使用原始yaw进行坐标转换
        yaw_for_conversion = float(self.ego_start_yaw_original)
        
        alpha = np.arctan2(float(stat[0]), float(stat[1]))  # 使用arctan2避免除零
        beta = yaw_for_conversion - alpha
        dist = np.linalg.norm(stat[:2])
        delta_x = dist * np.cos(beta)
        delta_y = dist * np.sin(beta)

        world_stat = np.zeros(4)
        world_stat[0] = delta_x + float(self.ego_start_pos[0])
        world_stat[1] = delta_y + float(self.ego_start_pos[1])
        world_stat[3] = float(stat[3]) + yaw_for_conversion

        return world_stat

    def batch_xyzr_world2local(self, stat):
        """批量将世界坐标转换为局部坐标
        
        v8.18: 使用原始yaw进行坐标转换
        """
        # 确保输入是numpy数组
        stat = np.asarray(stat, dtype=np.float64)
        ego_pos = np.asarray(self.ego_start_pos, dtype=np.float64)
        # v8.18: 使用原始yaw进行坐标转换
        ego_yaw = float(self.ego_start_yaw_original)
        
        # 处理除零情况
        dx = stat[:, 0] - ego_pos[0]
        dy = stat[:, 1] - ego_pos[1]
        beta = np.arctan2(dy, dx)
        alpha = ego_yaw - beta
        dist = np.linalg.norm(stat[:, :2] - ego_pos, axis=1)
        delta_x = dist * np.sin(alpha)
        delta_y = dist * np.cos(alpha)

        local_stat = np.zeros_like(stat, dtype=np.float64)
        local_stat[:, 0] = delta_x
        local_stat[:, 1] = delta_y
        local_stat[:, 3] = stat[:, 3] - ego_yaw

        return local_stat

    def get_route(self, stat):
        """
        获取从当前位置开始的路径
        
        v8.1: 增强版 - 如果NPC不在任何车道上，尝试找最近的车道
        """
        # stat: a, b, height, yaw, v
        if hasattr(stat, 'numpy'):
            stat_np = stat[:4].numpy()
        else:
            stat_np = stat[:4]
        curr_xyzr = self.xyzr_local2world(stat_np)
        
        lanes = self.vector_map.get_current_lane(curr_xyzr)

        # v8.1: 如果不在车道上，尝试找最近的车道
        if len(lanes) == 0:
            lanes = self._find_nearest_lane(curr_xyzr)

        if len(lanes) > 0:
            curr_lane = lanes[0]
            path = self.batch_xyzr_world2local(curr_lane.center.xyzh)
            total_path_length = np.linalg.norm(curr_lane.center.xy[1:] - curr_lane.center.xy[:-1], axis=1).sum()
            while total_path_length < self.PATH_LENGTH:
                next_lanes = list(curr_lane.next_lanes)
                if len(next_lanes) == 0:
                    break
                next_lane = self.vector_map.get_road_lane(next_lanes[np.random.randint(len(next_lanes))])
                path = np.vstack([path, self.batch_xyzr_world2local(next_lane.center.xyzh)])
                total_path_length += np.linalg.norm(next_lane.center.xy[1:] - next_lane.center.xy[:-1], axis=1).sum()
                curr_lane = next_lane
        else:
            path = None
        return path
    
    def _find_nearest_lane(self, world_pos, max_dist=20.0):
        """
        v8.1: 找到最近的车道（当NPC不在任何车道上时使用）
        
        Args:
            world_pos: [x, y, yaw, v] 世界坐标
            max_dist: 最大搜索距离
        
        Returns:
            最近车道的列表（与get_current_lane格式一致）
        """
        try:
            pos_xy = np.array([world_pos[0], world_pos[1]])
            
            best_lane = None
            best_dist = float('inf')
            
            # 遍历所有车道找最近的
            if hasattr(self.vector_map, 'lanes'):
                lanes_dict = self.vector_map.lanes
                if isinstance(lanes_dict, dict):
                    lanes_iter = lanes_dict.values()
                else:
                    lanes_iter = lanes_dict
                    
                for lane in lanes_iter:
                    if hasattr(lane, 'center') and hasattr(lane.center, 'xy'):
                        center_xy = np.array(lane.center.xy)
                        if len(center_xy) > 0:
                            dists = np.linalg.norm(center_xy - pos_xy, axis=1)
                            min_dist = dists.min()
                            if min_dist < best_dist and min_dist < max_dist:
                                best_dist = min_dist
                                best_lane = lane
            
            if best_lane is not None:
                return [best_lane]
            return []
        except Exception as e:
            print(f"[CachedUnifiedMap] Warning: _find_nearest_lane failed: {e}")
            return []


class UnifiedMap:
    """地图类 - 与原文件相同，需要完整nuScenes数据库"""
    
    def __init__(self, datapath, version, scene_name):
        self.datapath = datapath
        self.version = version

        self.dataset = UnifiedDataset(
            desired_data=[self.version],
            data_dirs={
                self.version: self.datapath,
            },
            cache_location="~/.unified_data_cache",
            only_types=[AgentType.VEHICLE],
            agent_interaction_distances=defaultdict(lambda: 50.0),
            desired_dt=0.1,
            num_workers=4,
            verbose=True,
        )

        self.map_api = MapAPI(self.dataset.cache_path)

        self.scene = None
        for scene in list(self.dataset.scenes()):
            if scene.name == scene_name:
                self.scene = scene
        assert self.scene is not None, f"Can't find scene {scene_name}"
        self.vector_map = self.map_api.get_map(
            f"{self.version}:{self.scene.location}"
        )
        self.ego_start_pos, self.ego_start_yaw = self.get_start_pose()
        # v8.15: 保存原始yaw用于坐标转换
        self.ego_start_yaw_original = float(self.ego_start_yaw)
        self.rectify_angle = 0
        if self.ego_start_yaw < 0:
            self.ego_start_yaw += np.pi
            self.rectify_angle = np.pi
        self.PATH_LENGTH = 100

    def get_start_pose(self):
        sim_scene: SimulationScene = SimulationScene(
            env_name=self.version,
            scene_name=f"sim_scene",
            scene=self.scene,
            dataset=self.dataset,
            init_timestep=0,
            freeze_agents=True,
        )
        obs = sim_scene.reset()
        assert obs.agent_name[0] == 'ego', 'The first agent is not ego'
        ego_start_pos = obs.curr_agent_state.position[0]
        ego_start_yaw = obs.curr_agent_state.heading[0]
        return ego_start_pos.numpy(), ego_start_yaw.item()

    def xyzr_local2world(self, stat):
        """v8.15: 使用原始yaw进行坐标转换"""
        # 使用arctan2避免除零
        alpha = np.arctan2(stat[0], stat[1])
        # v8.15: 使用原始yaw
        yaw_for_conversion = float(self.ego_start_yaw_original)
        beta = yaw_for_conversion - alpha
        dist = np.linalg.norm(stat[:2])
        delta_x = dist * np.cos(beta)
        delta_y = dist * np.sin(beta)

        world_stat = np.zeros(4)
        world_stat[0] = delta_x + self.ego_start_pos[0]
        world_stat[1] = delta_y + self.ego_start_pos[1]
        world_stat[3] = stat[3] + yaw_for_conversion

        return world_stat

    def batch_xyzr_world2local(self, stat):
        """v8.15: 使用原始yaw进行坐标转换"""
        # v8.15: 使用原始yaw
        yaw_for_conversion = float(self.ego_start_yaw_original)
        # 使用arctan2避免除零
        dx = stat[:, 0] - self.ego_start_pos[0]
        dy = stat[:, 1] - self.ego_start_pos[1]
        beta = np.arctan2(dy, dx)
        alpha = yaw_for_conversion - beta
        dist = np.linalg.norm(stat[:, :2] - self.ego_start_pos, axis=1)
        delta_x = dist * np.sin(alpha)
        delta_y = dist * np.cos(alpha)

        local_stat = np.zeros_like(stat)
        local_stat[:, 0] = delta_x
        local_stat[:, 1] = delta_y
        local_stat[:, 3] = stat[:, 3] - yaw_for_conversion

        return local_stat

    def get_route(self, stat):
        # stat: a, b, height, yaw, v
        curr_xyzr = self.xyzr_local2world(stat[:4].numpy())
        
        lanes = self.vector_map.get_current_lane(curr_xyzr)

        if len(lanes) > 0:
            curr_lane = lanes[0]
            path = self.batch_xyzr_world2local(curr_lane.center.xyzh)
            total_path_length = np.linalg.norm(curr_lane.center.xy[1:] - curr_lane.center.xy[:-1], axis=1).sum()
            while total_path_length < self.PATH_LENGTH:
                next_lanes = list(curr_lane.next_lanes)
                if len(next_lanes) == 0:
                    break
                next_lane = self.vector_map.get_road_lane(next_lanes[np.random.randint(len(next_lanes))])
                path = np.vstack([path, self.batch_xyzr_world2local(next_lane.center.xyzh)])
                total_path_length += np.linalg.norm(next_lane.center.xy[1:] - next_lane.center.xy[:-1], axis=1).sum()
                curr_lane = next_lane
        else:
            path = None
        return path
