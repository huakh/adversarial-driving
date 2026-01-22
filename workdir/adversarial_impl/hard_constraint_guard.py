# -*- coding: utf-8 -*-
"""
hard_constraint_guard.py - 硬约束保护模块

核心设计原则（参考 优化对抗行为方案设计.md）：
1. 执行层的最后防线，确保不违反硬约束
2. 硬约束不可协商：道路边界、静态障碍、最小速度、NPC碰撞、不可主动碰撞主车
3. 修正策略：只调整速度/航向，通过运动学重新计算位置，禁止直接修改坐标

硬约束列表：
1. 道路边界 - 绝对不能出界
2. 静态障碍 - 绝对不能穿模
3. 最小速度 - 绝对不能停车阻挡
4. NPC碰撞 - 绝对不能NPC对撞
5. 不可主动碰撞主车 - NPC不能主动撞向ego，但可以不躲避

关键区别（与现有 safety_shield.py）：
- 现有实现：直接修改 state[0], state[1]（导致闪现）
- 本模块：只调速度/航向，用 KinematicExecutor 重算位置
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict, Any, TYPE_CHECKING
from enum import Enum

from .kinematic_executor import KinematicExecutor, KinematicLimits
from .constants import (
    MIN_ADVERSARIAL_SPEED, MIN_GLOBAL_SPEED,
    COLLISION_DETECTION_THRESHOLD, SAFETY_CRITICAL_GAP
)

if TYPE_CHECKING:
    from .lane_graph import LaneGraph


class ViolationType(Enum):
    """违规类型"""
    NONE = "none"
    BOUNDARY = "boundary"
    STATIC_OBSTACLE = "static_obstacle"
    NPC_COLLISION = "npc_collision"
    EGO_ACTIVE_COLLISION = "ego_active_collision"
    MIN_SPEED = "min_speed"
    CONTINUITY = "continuity"


@dataclass
class GuardAction:
    """保护动作记录"""
    violation_type: ViolationType
    original_state: np.ndarray
    corrected_state: np.ndarray
    speed_factor: float
    reason: str


@dataclass 
class GuardConfig:
    """保护配置"""
    # v25.0: 边界检测 - 进一步放宽以支持十字路口等大范围转向场景
    max_lane_deviation: float = 6.0  # v25.0: 从 4.0 增加到 6.0 (允许更大范围转向)
    
    # v25.0: 碰撞检测阈值 - 允许更近距离对抗
    npc_collision_threshold: float = 4.0  # v25.0: 从 5.0 降低到 4.0
    npc_critical_threshold: float = 2.5   # v25.0: 从 3.5 降低到 2.5
    ego_safety_distance: float = 2.0      # v25.0: 从 3.0 降低到 2.0 (允许更近距离追赶)
    ego_approach_speed: float = 10.0      # v25.0: 从 5.0 增加到 10.0 (更高速度追赶不触发Guard)
    
    # v30.8新增：禁用NPC碰撞检查（对抗场景使用）
    # 问题：neighbors数组包含nuScenes原始场景的背景车辆，导致对抗NPC持续减速
    # 解决：对抗场景中禁用NPC碰撞检查，只保留Ego和边界检查
    disable_npc_collision_check: bool = True  # v30.8: 默认禁用NPC碰撞检查
    
    # 速度约束
    min_speed: float = 2.0
    
    # v25.0: 减速因子 - 减少干预力度
    boundary_speed_factor: float = 0.7    # v25.0: 从 0.6 增加到 0.7 (边界违规时减速更少)
    collision_speed_factor: float = 0.6   # v25.0: 从 0.5 增加到 0.6 (碰撞风险时减速更少)
    static_obstacle_speed_factor: float = 0.3  # 静态障碍时的减速因子
    
    # v25.0: 轨迹预测参数 - 减少过度保守
    trajectory_prediction_steps: int = 3  # v25.0: 从 5 减少到 3 (减少过度预测)


class HardConstraintGuard:
    """
    硬约束保护器
    
    职责：
    1. 检查提议状态是否违反硬约束
    2. 如果违反，通过调整速度/航向修正（禁止直接改位置）
    3. 记录保护动作用于日志
    
    核心原则：只调速度/航向，用运动学重算位置
    """
    
    def __init__(
        self,
        config: Optional[GuardConfig] = None,
        kinematic_executor: Optional[KinematicExecutor] = None
    ):
        """
        初始化保护器
        
        Args:
            config: 保护配置
            kinematic_executor: 运动学执行器（用于重算位置）
        """
        self.config = config or GuardConfig()
        self._executor = kinematic_executor or KinematicExecutor()
        self._lane_graph: Optional['LaneGraph'] = None
        self._static_obstacles: List[np.ndarray] = []
        
        # 保护动作记录
        self._actions: List[GuardAction] = []
        
        # v20.0新增：Guard冷却机制
        self._last_guard_time: float = -999.0
        self._guard_cooldown: float = 0.3  # 冷却时间0.3秒
        self._consecutive_guards: int = 0  # 连续guard次数
        self._max_consecutive_guards: int = 3  # 最多连续3次后强制冷却
    
    def set_lane_graph(self, lane_graph: 'LaneGraph'):
        """设置车道图"""
        self._lane_graph = lane_graph
    
    def set_static_obstacles(self, obstacles: List[np.ndarray]):
        """设置静态障碍物"""
        self._static_obstacles = obstacles
    
    def guard(
        self,
        proposed_state: np.ndarray,
        current_state: np.ndarray,
        ego_state: np.ndarray,
        other_npcs: Optional[List[np.ndarray]],
        dt: float,
        behavior_hint: Optional[str] = None,
        timestamp: float = 0.0
    ) -> np.ndarray:
        """
        执行硬约束保护
        
        Args:
            proposed_state: 提议的下一状态 [a, b, yaw, v]
            current_state: 当前状态 [a, b, yaw, v]
            ego_state: 主车状态 [a, b, yaw, v]
            other_npcs: 其他NPC状态列表
            dt: 时间步长
            behavior_hint: v20.0新增 - 当前行为提示，用于调整Guard敏感度
            timestamp: v20.0新增 - 当前时间戳，用于冷却计时
        
        Returns:
            safe_state: 安全修正后的状态 [a, b, yaw, v]
        """
        self._actions.clear()
        state = proposed_state.copy()
        
        # v20.0: Guard冷却机制检测
        # 如果连续guard次数过多，进入强制冷却期
        if self._consecutive_guards >= self._max_consecutive_guards:
            if timestamp - self._last_guard_time < self._guard_cooldown * 2:
                # 强制冷却期，只检测紧急碰撞
                if not self._is_critical_collision(state, ego_state, other_npcs):
                    self._consecutive_guards = 0  # 重置计数
                    return proposed_state
            else:
                self._consecutive_guards = 0  # 冷却完成，重置
        
        # v25.0: 追赶/接近阶段放宽约束（进一步放宽以支持对抗行为）
        is_approach_phase = behavior_hint in ('chase', 'follow_close', 'approach', 'cutin', 'squeeze')
        
        # v26.0新增：侧方转向阶段使用更宽松的约束
        # 侧方NPC需要大角度转向时（如十字路口场景），边界检测应该更宽松
        is_lateral_turn = behavior_hint in ('lateral_turn', 'lateral_approach', 'turn')
        
        # 临时调整阈值（追赶阶段更宽松）
        original_ego_safety = self.config.ego_safety_distance
        original_ego_approach_speed = self.config.ego_approach_speed
        original_max_lane_deviation = self.config.max_lane_deviation
        original_boundary_speed_factor = self.config.boundary_speed_factor
        
        if is_lateral_turn:
            # v26.0: 侧方转向场景使用最宽松的约束
            # 允许大范围偏离车道（转向需要跨越车道线）
            self.config.ego_safety_distance = 1.0  # 允许更近距离
            self.config.ego_approach_speed = 25.0  # 允许更高速度接近
            self.config.max_lane_deviation = 15.0  # 允许非常大的偏离（跨车道转向）
            self.config.boundary_speed_factor = 0.85  # 边界违规时减速更少
        elif is_approach_phase:
            self.config.ego_safety_distance = 1.5  # v25.0: 从2.0降低到1.5，允许更近距离
            self.config.ego_approach_speed = 20.0  # v25.0: 从15.0增加到20.0，允许更高接近速度
            self.config.max_lane_deviation = 10.0  # v25.0: 从6.0增加到10.0，允许更大偏离（十字路口场景）
        
        # === 检查顺序（按优先级）===
        
        # 0. 主动碰撞主车检查 - 最高优先级
        if self._will_actively_hit_ego(state, current_state, ego_state):
            state = self._correct_ego_approach(state, current_state, ego_state, dt)
            self._actions.append(GuardAction(
                violation_type=ViolationType.EGO_ACTIVE_COLLISION,
                original_state=proposed_state.copy(),
                corrected_state=state.copy(),
                speed_factor=self.config.collision_speed_factor,
                reason="active_approach_to_ego"
            ))
        
        # 1. 道路边界检查
        boundary_violation = self._check_boundary(state)
        if boundary_violation:
            state = self._correct_boundary(state, current_state, dt)
            self._actions.append(GuardAction(
                violation_type=ViolationType.BOUNDARY,
                original_state=proposed_state.copy(),
                corrected_state=state.copy(),
                speed_factor=self.config.boundary_speed_factor,
                reason="out_of_road"
            ))
        
        # 2. 静态障碍检查
        if self._check_static_collision(state):
            state = self._correct_static_collision(state, current_state, dt)
            self._actions.append(GuardAction(
                violation_type=ViolationType.STATIC_OBSTACLE,
                original_state=proposed_state.copy(),
                corrected_state=state.copy(),
                speed_factor=self.config.static_obstacle_speed_factor,
                reason="static_obstacle"
            ))
        
        # 3. NPC碰撞检查
        # v30.8: 如果配置禁用NPC碰撞检查，跳过此步
        # 这对于对抗场景很重要：neighbors数组包含nuScenes原始场景的背景车辆
        # 这些背景车辆不应该阻止对抗NPC的攻击行为
        if other_npcs and not self.config.disable_npc_collision_check:
            collision_npc = self._check_npc_collision(state, other_npcs)
            if collision_npc is not None:
                state = self._correct_npc_collision(state, current_state, collision_npc, dt)
                self._actions.append(GuardAction(
                    violation_type=ViolationType.NPC_COLLISION,
                    original_state=proposed_state.copy(),
                    corrected_state=state.copy(),
                    speed_factor=0.7,
                    reason="npc_collision_risk"
                ))
        
        # 4. 最小速度保护
        if state[3] < self.config.min_speed:
            state[3] = self.config.min_speed
            # 用新速度重算位置
            state = self._executor.recompute_position(
                current_state, state[3], state[2], dt
            )
            self._actions.append(GuardAction(
                violation_type=ViolationType.MIN_SPEED,
                original_state=proposed_state.copy(),
                corrected_state=state.copy(),
                speed_factor=1.0,
                reason="min_speed_floor"
            ))
        
        # v20.0: 恢复原始阈值
        if is_approach_phase or is_lateral_turn:
            self.config.ego_safety_distance = original_ego_safety
            self.config.ego_approach_speed = original_ego_approach_speed
            self.config.max_lane_deviation = original_max_lane_deviation
            self.config.boundary_speed_factor = original_boundary_speed_factor
        
        # v20.0: 更新冷却计时
        if self.had_violation():
            self._consecutive_guards += 1
            self._last_guard_time = timestamp
            # #region agent log
            import json
            try:
                violation_types = [a.violation_type.value for a in self._actions]
                with open('/home/huakanghui/code/HUGSIM/.cursor/debug.log', 'a') as f:
                    f.write(json.dumps({"hypothesisId": "C", "location": "hard_constraint_guard.py:guard:violation", "message": "Guard介入", "data": {"violations": violation_types, "consecutive_guards": self._consecutive_guards, "behavior_hint": behavior_hint}, "timestamp": __import__('time').time()}) + '\n')
            except: pass
            # #endregion
        else:
            self._consecutive_guards = 0
        
        return state
    
    def _is_critical_collision(
        self,
        state: np.ndarray,
        ego_state: np.ndarray,
        other_npcs: Optional[List[np.ndarray]]
    ) -> bool:
        """
        v20.0新增：检测是否有紧急碰撞风险
        
        只检测真正紧急的碰撞，用于冷却期的最小化干预
        v30.8: 尊重 disable_npc_collision_check 设置
        """
        # 与Ego的紧急碰撞检测（距离<2m）
        dist_to_ego = np.linalg.norm(state[:2] - ego_state[:2])
        if dist_to_ego < 2.0:
            return True
        
        # v30.8: 如果禁用NPC碰撞检查，跳过此步
        if self.config.disable_npc_collision_check:
            return False
        
        # 与其他NPC的紧急碰撞检测
        if other_npcs:
            for npc in other_npcs:
                if npc is not None:
                    dist = np.linalg.norm(state[:2] - npc[:2])
                    if dist < 2.5:
                        return True
        
        return False
    
    def _will_actively_hit_ego(
        self,
        proposed: np.ndarray,
        current: np.ndarray,
        ego_state: np.ndarray
    ) -> bool:
        """
        v23.0修改: 检查NPC是否会**高速主动**撞向ego
        
        注意：对抗行为的目的就是接近Ego进行对抗，所以：
        - 允许NPC接近Ego（正常对抗）
        - 只阻止NPC以极高速度直接撞向Ego（物理不合理）
        
        判断条件（v23.0放宽）：
        1. 与ego距离非常近 (<2m) - v23.0: 从5m降到2m
        2. 速度方向直指ego
        3. 接近速度极快 (>8m/s) - v23.0: 从5m/s提高到8m/s
        
        这样允许正常的对抗行为，但防止物理上不合理的高速碰撞
        """
        ego_pos = ego_state[:2]
        npc_pos = proposed[:2]
        
        dist_to_ego = np.linalg.norm(ego_pos - npc_pos)
        
        # v23.0: 只在非常近距离时才检测（2m）
        CRITICAL_DIST = 2.0  # v23.0: 从config.ego_safety_distance降低到2m
        CRITICAL_APPROACH_SPEED = 8.0  # v23.0: 只阻止极高速接近
        
        result = False
        if dist_to_ego < CRITICAL_DIST:
            # 计算NPC速度方向 (HUGSIM坐标系)
            npc_vel_dir = np.array([-np.sin(proposed[2]), np.cos(proposed[2])])
            
            # 计算指向ego的向量
            to_ego = ego_pos - npc_pos
            to_ego_norm = to_ego / (dist_to_ego + 1e-6)
            
            # 计算接近速度
            approach_speed = np.dot(npc_vel_dir, to_ego_norm) * proposed[3]
            
            # v23.0: 只有极高速接近才触发
            if approach_speed > CRITICAL_APPROACH_SPEED:
                result = True
            
            # #region agent log
            import json
            try:
                with open('/home/huakanghui/code/HUGSIM/.cursor/debug.log', 'a') as f:
                    f.write(json.dumps({"hypothesisId": "C", "location": "hard_constraint_guard.py:_will_actively_hit_ego", "message": "主动碰撞检测", "data": {"dist_to_ego": float(dist_to_ego), "approach_speed": float(approach_speed), "npc_speed": float(proposed[3]), "triggered": result}, "timestamp": __import__('time').time()}) + '\n')
            except: pass
            # #endregion
        
        return result
    
    def _correct_ego_approach(
        self,
        proposed: np.ndarray,
        current: np.ndarray,
        ego_state: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """
        修正主动接近ego的行为
        
        策略：大幅减速，但保持最小速度
        """
        new_v = max(self.config.min_speed, proposed[3] * self.config.collision_speed_factor)
        return self._executor.recompute_position(current, new_v, proposed[2], dt)
    
    def _check_boundary(self, state: np.ndarray) -> bool:
        """检查是否越界"""
        if self._lane_graph is None:
            return False
        
        local_pos = np.array([state[0], state[1]])
        dist = self._lane_graph.get_distance_to_lane_local(local_pos)
        
        if dist is not None and dist > self.config.max_lane_deviation:
            return True
        
        return False
    
    def _correct_boundary(
        self,
        proposed: np.ndarray,
        current: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """
        修正边界违规
        
        策略：减速，让轨迹自然回归道路
        """
        new_v = max(self.config.min_speed, proposed[3] * self.config.boundary_speed_factor)
        return self._executor.recompute_position(current, new_v, proposed[2], dt)
    
    def _check_static_collision(self, state: np.ndarray) -> bool:
        """检查静态障碍碰撞"""
        if not self._static_obstacles:
            return False
        
        pos = state[:2]
        for obstacle in self._static_obstacles:
            if np.linalg.norm(pos - obstacle[:2]) < 1.5:  # 1.5m安全距离
                return True
        
        return False
    
    def _correct_static_collision(
        self,
        proposed: np.ndarray,
        current: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """
        修正静态障碍碰撞
        
        策略：大幅减速
        """
        new_v = max(self.config.min_speed, proposed[3] * self.config.static_obstacle_speed_factor)
        return self._executor.recompute_position(current, new_v, proposed[2], dt)
    
    def _check_npc_collision(
        self,
        state: np.ndarray,
        other_npcs: List[np.ndarray]
    ) -> Optional[np.ndarray]:
        """
        v12.0: 增强版NPC碰撞检测
        
        检查：
        1. 当前位置距离
        2. 预测轨迹是否会碰撞
        
        Returns:
            碰撞风险最高的NPC状态，或None
        """
        pos = state[:2]
        min_dist = float('inf')
        closest_npc = None
        
        for npc in other_npcs:
            if npc is None:
                continue
            
            # 当前距离检测
            dist = np.linalg.norm(pos - npc[:2])
            if dist < self.config.npc_collision_threshold and dist < min_dist:
                min_dist = dist
                closest_npc = npc
                continue
            
            # v12.0: 预测轨迹碰撞检测
            # 如果两车在接下来几步会碰撞，提前减速
            if self._will_trajectory_collide(state, npc):
                if dist < min_dist:
                    min_dist = dist
                    closest_npc = npc
        
        return closest_npc
    
    def _will_trajectory_collide(
        self,
        state1: np.ndarray,
        state2: np.ndarray,
        dt: float = 0.2
    ) -> bool:
        """
        v12.0: 预测两车轨迹是否会碰撞
        
        Args:
            state1, state2: 两车状态 [a, b, yaw, v]
            dt: 时间步长
        
        Returns:
            是否会碰撞
        """
        steps = self.config.trajectory_prediction_steps
        
        # 预测两条轨迹
        pos1 = state1[:2].copy()
        yaw1 = state1[2]
        v1 = state1[3]
        
        pos2 = state2[:2].copy()
        yaw2 = state2[2]
        v2 = state2[3]
        
        for _ in range(steps):
            # NPC运动学: a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
            pos1[0] = pos1[0] - v1 * np.sin(yaw1) * dt
            pos1[1] = pos1[1] + v1 * np.cos(yaw1) * dt
            
            pos2[0] = pos2[0] - v2 * np.sin(yaw2) * dt
            pos2[1] = pos2[1] + v2 * np.cos(yaw2) * dt
            
            dist = np.linalg.norm(pos1 - pos2)
            if dist < self.config.npc_critical_threshold:
                return True
        
        return False
    
    def _correct_npc_collision(
        self,
        proposed: np.ndarray,
        current: np.ndarray,
        other_npc: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """
        v12.0: 增强版NPC碰撞修正
        
        策略：
        1. 距离越近减速越多
        2. 考虑相对速度和位置决定减速量
        """
        # 计算距离
        dist = np.linalg.norm(proposed[:2] - other_npc[:2])
        
        # v12.0: 计算谁在前面（根据纵向位置）
        # 后面的车应该减速
        npc_yaw = proposed[2]
        forward = np.array([-np.sin(npc_yaw), np.cos(npc_yaw)])
        rel_pos = other_npc[:2] - proposed[:2]
        is_behind = np.dot(rel_pos, forward) < 0  # other_npc在后面
        
        # v12.0: 如果other_npc在后面，当前NPC保持速度（让后车减速）
        if is_behind:
            speed_factor = 0.9  # 只稍微减速
        else:
            # other_npc在前面，根据距离减速
            if dist < self.config.npc_critical_threshold:
                speed_factor = 0.3
            elif dist < 4.0:
                speed_factor = 0.5
            else:
                speed_factor = 0.7
        
        new_v = max(self.config.min_speed, proposed[3] * speed_factor)
        return self._executor.recompute_position(current, new_v, proposed[2], dt)
    
    def get_actions(self) -> List[GuardAction]:
        """获取本次保护动作"""
        return self._actions.copy()
    
    def had_violation(self) -> bool:
        """检查是否有违规"""
        return len(self._actions) > 0
    
    def get_violation_types(self) -> List[ViolationType]:
        """获取违规类型列表"""
        return [action.violation_type for action in self._actions]


class GlobalHardConstraintGuard:
    """
    全局硬约束保护器
    
    对所有NPC统一执行硬约束保护
    """
    
    def __init__(self, config: Optional[GuardConfig] = None):
        """
        初始化全局保护器
        """
        self.config = config or GuardConfig()
        self._executor = KinematicExecutor()
        self._guards: Dict[str, HardConstraintGuard] = {}
        self._lane_graph: Optional['LaneGraph'] = None
    
    def set_lane_graph(self, lane_graph: 'LaneGraph'):
        """设置车道图"""
        self._lane_graph = lane_graph
        for guard in self._guards.values():
            guard.set_lane_graph(lane_graph)
    
    def get_or_create_guard(self, agent_id: str) -> HardConstraintGuard:
        """获取或创建单个NPC的保护器"""
        if agent_id not in self._guards:
            guard = HardConstraintGuard(self.config, self._executor)
            if self._lane_graph:
                guard.set_lane_graph(self._lane_graph)
            self._guards[agent_id] = guard
        return self._guards[agent_id]
    
    def guard_all(
        self,
        proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        ego_state: np.ndarray,
        ego_id: str,
        dt: float
    ) -> Dict[str, np.ndarray]:
        """
        对所有NPC执行硬约束保护
        
        Args:
            proposals: {agent_id: proposed_state}
            current_states: {agent_id: current_state}
            ego_state: 主车状态
            ego_id: 主车ID
            dt: 时间步长
        
        Returns:
            {agent_id: safe_state}
        """
        # 如果缺少ego状态，直接返回原提案以避免崩溃
        if ego_state is None:
            return proposals

        safe_proposals = {}
        
        # 收集其他NPC状态
        npc_ids = [k for k in proposals.keys() if k != ego_id]
        
        for agent_id, proposed in proposals.items():
            if agent_id == ego_id:
                # ego不做保护
                safe_proposals[agent_id] = proposed.copy()
                continue
            
            # 收集其他NPC
            other_npcs = [
                proposals[other_id] for other_id in npc_ids
                if other_id != agent_id
            ]
            
            current = current_states.get(agent_id, proposed)
            guard = self.get_or_create_guard(agent_id)
            
            safe_state = guard.guard(
                proposed_state=proposed,
                current_state=current,
                ego_state=ego_state,
                other_npcs=other_npcs,
                dt=dt
            )
            
            safe_proposals[agent_id] = safe_state
        
        return safe_proposals
    
    def get_all_actions(self) -> Dict[str, List[GuardAction]]:
        """获取所有保护动作"""
        return {
            agent_id: guard.get_actions()
            for agent_id, guard in self._guards.items()
        }

