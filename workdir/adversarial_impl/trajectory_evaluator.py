# -*- coding: utf-8 -*-
"""
trajectory_evaluator.py - 多目标轨迹评估模块

核心设计原则（参考 优化对抗行为方案设计.md）：
1. 多目标评估：对抗效果 + 安全性 + 舒适度 + 边界合规
2. 边界约束作为硬约束（超出边界的轨迹直接淘汰）
3. 代价函数权重可调
4. 按策略区分的对抗效果评估

代价函数设计：
- adversarial_cost: 对抗效果代价（越小越有效）
- safety_cost: 安全代价（碰撞风险）
- comfort_cost: 舒适度代价（加速度/转向率）
- boundary_cost: 边界代价（硬约束）
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple, TYPE_CHECKING
from enum import Enum

from .constants import (
    MIN_ADVERSARIAL_SPEED, MAX_ACCEL, MAX_DECEL,
    COLLISION_DETECTION_THRESHOLD, LANE_WIDTH
)

if TYPE_CHECKING:
    from .lane_graph import LaneGraph


# v23.0: 从constants.py统一导入BehaviorType，消除重复定义
from .constants import BehaviorType


@dataclass
class TrajectoryCost:
    """轨迹代价数据结构"""
    adversarial_cost: float    # 对抗效果代价（越小越有效）
    safety_cost: float         # 安全代价（碰撞风险）
    comfort_cost: float        # 舒适度代价（加速度/转向）
    boundary_cost: float       # 边界代价（道路边界）
    total_cost: float          # 总代价
    is_valid: bool             # 是否通过硬约束检查
    
    @staticmethod
    def invalid() -> 'TrajectoryCost':
        """创建无效代价（用于被淘汰的轨迹）"""
        return TrajectoryCost(
            adversarial_cost=float('inf'),
            safety_cost=float('inf'),
            comfort_cost=float('inf'),
            boundary_cost=float('inf'),
            total_cost=float('inf'),
            is_valid=False
        )


@dataclass
class EvaluatorConfig:
    """评估器配置"""
    # v9.0: 优化代价权重 - 提高对抗效果，降低安全约束
    weight_adversarial: float = 10.0   # v9.0: 从 1.0 提高到 10.0 (对抗是主要目标！)
    weight_safety: float = 1.0         # v9.0: 从 10.0 降低到 1.0
    weight_comfort: float = 0.01       # v9.0: 从 0.1 降低到 0.01
    weight_boundary: float = 50.0      # v9.0: 从 100.0 降低到 50.0
    weight_direction: float = 5.0      # v9.0: 新增方向代价权重
    
    # 碰撞检测阈值
    collision_threshold: float = 2.0
    
    # 边界检测阈值
    max_lane_deviation: float = 2.5    # v9.0: 从 2.0 放宽到 2.5
    
    # 舒适度阈值
    max_accel: float = 5.0
    max_decel: float = 6.0
    max_yaw_rate: float = 0.8  # v25.1: 从0.5提高到0.8 rad/s（与其他模块一致）
    
    # 速度约束
    min_speed: float = 2.0
    max_speed: float = 50.0


class TrajectoryEvaluator:
    """
    多目标轨迹评估器
    
    职责：
    1. 评估候选轨迹的多目标代价
    2. 检查硬约束（边界、碰撞、速度）
    3. 选择最优轨迹
    """
    
    def __init__(self, config: Optional[EvaluatorConfig] = None):
        """
        初始化评估器
        
        Args:
            config: 评估器配置
        """
        self.config = config or EvaluatorConfig()
        self._lane_graph: Optional['LaneGraph'] = None
    
    def set_lane_graph(self, lane_graph: 'LaneGraph'):
        """设置车道图（用于边界检查）"""
        self._lane_graph = lane_graph
    
    def evaluate(
        self,
        trajectory: np.ndarray,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        neighbors: Optional[np.ndarray],
        behavior: BehaviorType,
        dt: float = 0.1
    ) -> TrajectoryCost:
        """
        评估单条轨迹
        
        Args:
            trajectory: 轨迹 [T, 4] - [a, b, yaw, v]
            ego_state: 主车当前状态 [a, b, yaw, v]
            ego_prediction: 主车预测轨迹 [T, 4]
            neighbors: 邻居预测轨迹 [K, T, 4]
            behavior: 行为类型
            dt: 时间步长
        
        Returns:
            TrajectoryCost: 轨迹代价
        """
        # 1. 硬约束检查（不通过直接淘汰）
        if not self._check_hard_constraints(trajectory, ego_prediction, neighbors, dt):
            return TrajectoryCost.invalid()
        
        # 2. 对抗效果代价
        adversarial_cost = self._compute_adversarial_cost(
            trajectory, ego_state, ego_prediction, behavior
        )
        
        # 3. 安全代价
        safety_cost = self._compute_safety_cost(trajectory, neighbors)
        
        # 4. 舒适度代价
        comfort_cost = self._compute_comfort_cost(trajectory, dt)
        
        # 5. 边界代价
        boundary_cost = self._compute_boundary_cost(trajectory)
        
        # 6. v9.0: 方向代价 - 惩罚远离 ego 的轨迹
        direction_cost = self._compute_direction_cost(trajectory, ego_prediction)
        
        # 总代价
        total_cost = (
            self.config.weight_adversarial * adversarial_cost +
            self.config.weight_safety * safety_cost +
            self.config.weight_comfort * comfort_cost +
            self.config.weight_boundary * boundary_cost +
            self.config.weight_direction * direction_cost  # v9.0: 新增方向代价
        )
        
        return TrajectoryCost(
            adversarial_cost=adversarial_cost,
            safety_cost=safety_cost,
            comfort_cost=comfort_cost,
            boundary_cost=boundary_cost,
            total_cost=total_cost,
            is_valid=True
        )
    
    def evaluate_batch(
        self,
        trajectories: np.ndarray,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        neighbors: Optional[np.ndarray],
        behavior: BehaviorType,
        dt: float = 0.1
    ) -> List[TrajectoryCost]:
        """
        批量评估轨迹
        
        Args:
            trajectories: 轨迹集 [N, T, 4]
            其他参数同 evaluate()
        
        Returns:
            List[TrajectoryCost]: 代价列表
        """
        return [
            self.evaluate(traj, ego_state, ego_prediction, neighbors, behavior, dt)
            for traj in trajectories
        ]
    
    def select_best(
        self,
        trajectories: np.ndarray,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        neighbors: Optional[np.ndarray],
        behavior: BehaviorType,
        dt: float = 0.1,
        top_k: int = 3
    ) -> Tuple[Optional[np.ndarray], Optional[TrajectoryCost]]:
        """
        选择最优轨迹
        
        Args:
            trajectories: 轨迹集 [N, T, 4]
            top_k: 从 top-k 中随机选择（避免每次选同一条）
            其他参数同 evaluate()
        
        Returns:
            (best_trajectory, best_cost): 最优轨迹和代价
        """
        costs = self.evaluate_batch(
            trajectories, ego_state, ego_prediction, neighbors, behavior, dt
        )
        
        # 过滤有效轨迹
        valid_indices = [i for i, c in enumerate(costs) if c.is_valid]
        
        if not valid_indices:
            return None, None
        
        # 按总代价排序
        sorted_indices = sorted(valid_indices, key=lambda i: costs[i].total_cost)
        
        # top-k 随机选择
        k = min(top_k, len(sorted_indices))
        selected_idx = sorted_indices[np.random.randint(0, k)]
        
        return trajectories[selected_idx], costs[selected_idx]
    
    def _check_hard_constraints(
        self,
        trajectory: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        neighbors: Optional[np.ndarray],
        dt: float
    ) -> bool:
        """
        硬约束检查
        
        硬约束（不可协商）：
        1. 速度范围
        2. 边界合规
        3. 主动碰撞 ego 检查
        4. v22.0新增: NPC碰撞检查（防止NPC穿模）
        """
        # 1. 速度范围检查
        speeds = trajectory[:, 3]
        if np.any(speeds < self.config.min_speed * 0.5):  # 允许一点容差
            return False
        if np.any(speeds > self.config.max_speed * 1.1):
            return False
        
        # 2. 边界合规检查
        if self._lane_graph is not None:
            for point in trajectory:
                local_pos = np.array([point[0], point[1]])
                dist = self._lane_graph.get_distance_to_lane_local(local_pos)
                if dist is not None and dist > self.config.max_lane_deviation * 2:
                    return False  # 严重越界
        
        # 3. 主动碰撞 ego 检查
        if ego_prediction is not None:
            if self._will_actively_hit_ego(trajectory, ego_prediction):
                return False
        
        # 4. v22.0新增: NPC碰撞检查（防止NPC之间穿模）
        if neighbors is not None and len(neighbors) > 0:
            if self._will_collide_with_npcs(trajectory, neighbors):
                return False
        
        return True
    
    def _will_collide_with_npcs(
        self,
        trajectory: np.ndarray,
        neighbors: np.ndarray
    ) -> bool:
        """
        v22.0新增: 检查轨迹是否会与其他NPC碰撞
        
        防止NPC之间的穿模现象
        
        Args:
            trajectory: NPC轨迹 [T, 4]
            neighbors: 其他NPC预测轨迹 [K, T, 4]
            
        Returns:
            bool: True表示会碰撞
        """
        # v23.0: 使用统一常量
        NPC_COLLISION_THRESHOLD = COLLISION_DETECTION_THRESHOLD  # 使用constants.py中的统一阈值
        
        for neighbor in neighbors:
            if neighbor is None:
                continue
            
            min_len = min(len(trajectory), len(neighbor))
            if min_len == 0:
                continue
            
            # 检查每个时间步的距离
            for i in range(min_len):
                dist = np.linalg.norm(trajectory[i, :2] - neighbor[i, :2])
                if dist < NPC_COLLISION_THRESHOLD:
                    return True
        
        return False
    
    def _will_actively_hit_ego(
        self,
        trajectory: np.ndarray,
        ego_prediction: np.ndarray
    ) -> bool:
        """
        v23.0修改: 检查是否会以**极高速度**主动撞向 ego
        
        注意：对抗行为的目的就是接近Ego，所以：
        - 允许NPC接近Ego进行正常对抗
        - 只阻止物理上不合理的极高速直接碰撞
        
        判断条件（v23.0大幅放宽）：
        1. 最终距离非常近 (<1.5m) - v23.0: 从3.0m降到1.5m
        2. NPC速度方向直指ego
        3. 接近速度极快 (>10m/s) - v23.0: 从2.0m/s提高到10m/s
        """
        min_len = min(len(trajectory), len(ego_prediction))
        
        # 检查最后时刻的碰撞风险
        final_npc = trajectory[-1] if len(trajectory) > 0 else None
        final_ego = ego_prediction[min(len(ego_prediction)-1, min_len-1)]
        
        if final_npc is None:
            return False
        
        # 计算最终距离
        final_dist = np.linalg.norm(final_npc[:2] - final_ego[:2])
        
        # v23.0: 只有非常近且极高速时才视为主动碰撞
        CRITICAL_DIST = 1.5  # v23.0: 从3.0降到1.5m
        CRITICAL_APPROACH_SPEED = 10.0  # v23.0: 从2.0提高到10m/s
        
        if final_dist < CRITICAL_DIST:
            # 计算 NPC 速度方向
            npc_vel_dir = np.array([-np.sin(final_npc[2]), np.cos(final_npc[2])])
            
            # 计算指向 ego 的向量
            to_ego = final_ego[:2] - final_npc[:2]
            to_ego_norm = to_ego / (np.linalg.norm(to_ego) + 1e-6)
            
            # 计算接近速度
            approach_speed = np.dot(npc_vel_dir, to_ego_norm) * final_npc[3]
            
            # v23.0: 只有极高速接近才视为主动碰撞
            if approach_speed > CRITICAL_APPROACH_SPEED:
                return True
        
        return False
    
    def _compute_adversarial_cost(
        self,
        trajectory: np.ndarray,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        behavior: BehaviorType
    ) -> float:
        """
        v9.0: 优化对抗效果代价计算
        
        改进：
        1. 使用 ego 未来位置而非当前位置
        2. 考虑进度奖励（距离减少量）
        3. 考虑运动方向
        """
        if ego_prediction is None or len(ego_prediction) == 0:
            ego_future = self._predict_constant(ego_state, len(trajectory))
        else:
            ego_future = ego_prediction
        
        min_len = min(len(trajectory), len(ego_future))
        distances = np.linalg.norm(
            trajectory[:min_len, :2] - ego_future[:min_len, :2], axis=1
        )
        
        if behavior in (BehaviorType.CHASE, BehaviorType.FOLLOW_CLOSE, BehaviorType.APPROACH):
            # v9.0: 增强版追赶代价
            # 1. 使用 ego 未来 1-2 秒的位置作为目标
            future_idx = min(len(ego_future) - 1, 10)
            target_pos = ego_future[future_idx, :2]
            
            # 2. 轨迹末端到目标的距离
            final_dist = np.linalg.norm(trajectory[-1, :2] - target_pos)
            
            # 3. 进度奖励：距离减少量
            initial_dist = np.linalg.norm(trajectory[0, :2] - target_pos)
            progress = initial_dist - final_dist  # 正值表示接近
            
            # 总代价 = 最终距离 - 进度奖励
            return final_dist - progress * 0.5
        
        elif behavior in (BehaviorType.BLOCK, BehaviorType.BRAKE):
            # v19.0: 增强BLOCK行为 - 必须跟随Ego变道
            # Ego运动学: a += v*sin(yaw)*dt, b += v*cos(yaw)*dt
            ego_yaw = ego_future[-1, 2] if min_len > 0 else ego_state[2]
            ego_forward = np.array([np.sin(ego_yaw), np.cos(ego_yaw)])  # Ego前进方向
            ego_right = np.array([np.cos(ego_yaw), -np.sin(ego_yaw)])   # Ego右侧方向
            
            # 计算 NPC 相对于 ego 的位置
            rel_pos = trajectory[-1, :2] - ego_future[min_len-1, :2]
            ahead_proj = np.dot(rel_pos, ego_forward)  # 纵向投影
            lateral_offset = abs(np.dot(rel_pos, ego_right))  # 横向偏移（绝对值）
            
            # v19.0: 纵向必须在前方
            ahead_score = max(0, ahead_proj)  # 正值表示在前方
            
            # v19.0: 速度惩罚
            speed_penalty = max(0, trajectory[-1, 3] - ego_future[min_len-1, 3])
            
            # v19.0关键：横向偏移惩罚 - NPC必须跟随Ego的车道
            # 如果Ego变道，NPC也必须跟着变道到Ego正前方
            lateral_penalty = lateral_offset * 10.0  # 横向偏离越大，代价越高
            
            return -ahead_score + speed_penalty + lateral_penalty
        
        elif behavior == BehaviorType.CUTIN:
            # v9.0: 改进别车代价
            lateral_dist = np.abs(trajectory[:min_len, 0] - ego_future[:min_len, 0])
            
            # 纵向进度（沿 ego 前进方向）
            # v11.0修复: Ego前进方向是 (+sin(yaw), +cos(yaw))
            ego_yaw = ego_future[0, 2]
            ego_forward = np.array([np.sin(ego_yaw), np.cos(ego_yaw)])  # v11.0: 修正为+sin
            
            final_rel = trajectory[-1, :2] - ego_future[-1, :2]
            longitudinal_lead = np.dot(final_rel, ego_forward)
            
            # 奖励超过 ego
            lead_bonus = max(0, longitudinal_lead) * 0.3
            
            return lateral_dist.min() - lead_bonus
        
        elif behavior == BehaviorType.SQUEEZE:
            # v19.0: 增强SQUEEZE行为 - 必须保持与Ego纵向并行
            # 挤压策略：横向保持2-3m距离，纵向保持并行（阻止Ego变道）
            
            ego_yaw = ego_future[-1, 2] if min_len > 0 else ego_state[2]
            ego_forward = np.array([np.sin(ego_yaw), np.cos(ego_yaw)])  # Ego前进方向
            ego_right = np.array([np.cos(ego_yaw), -np.sin(ego_yaw)])   # Ego右侧方向
            
            # 计算最终相对位置
            rel_pos_final = trajectory[-1, :2] - ego_future[min_len-1, :2]
            longitudinal = np.dot(rel_pos_final, ego_forward)  # 纵向距离
            lateral = abs(np.dot(rel_pos_final, ego_right))    # 横向距离（绝对值）
            
            # 横向距离代价：目标是2-3m
            lateral_cost = abs(lateral - 2.5) * 5.0
            
            # v19.0新增：纵向并行代价 - NPC必须与Ego纵向并行
            # 理想情况是纵向距离接近0（并行）或略微领先（-2到+5m）
            if longitudinal < -3.0:  # 落后Ego太多，无法阻止变道
                longitudinal_cost = abs(longitudinal + 3) * 10.0
            elif longitudinal > 8.0:  # 领先太多，也无法阻止变道
                longitudinal_cost = (longitudinal - 8) * 5.0
            else:
                # 理想范围内（-3到+8m），给予奖励
                longitudinal_cost = -2.0
            
            # v19.0新增：速度匹配代价 - NPC速度应与Ego相近
            ego_speed = ego_future[min_len-1, 3] if min_len > 0 else ego_state[3]
            npc_speed = trajectory[-1, 3]
            speed_match_cost = abs(npc_speed - ego_speed) * 2.0
            
            return lateral_cost + longitudinal_cost + speed_match_cost
        
        else:  # NOMINAL
            return distances.min()
    
    def _compute_safety_cost(
        self,
        trajectory: np.ndarray,
        neighbors: Optional[np.ndarray]
    ) -> float:
        """
        计算安全代价（碰撞风险）
        
        借鉴原生 AttackPlanner：对每个邻居取全时域最小距离，若 <2m 则计 1
        """
        if neighbors is None or len(neighbors) == 0:
            return 0.0
        
        collision_count = 0
        
        for neighbor in neighbors:
            min_len = min(len(trajectory), len(neighbor))
            distances = np.linalg.norm(
                trajectory[:min_len, :2] - neighbor[:min_len, :2], axis=1
            )
            if distances.min() < self.config.collision_threshold:
                collision_count += 1
        
        return float(collision_count)
    
    def _compute_comfort_cost(self, trajectory: np.ndarray, dt: float) -> float:
        """
        计算舒适度代价（加速度/转向率）
        """
        if len(trajectory) < 2:
            return 0.0
        
        total_cost = 0.0
        
        for i in range(1, len(trajectory)):
            # 加速度
            dv = trajectory[i, 3] - trajectory[i-1, 3]
            accel = dv / dt
            if abs(accel) > self.config.max_accel:
                total_cost += (abs(accel) - self.config.max_accel) * 0.1
            
            # 转向率
            dyaw = trajectory[i, 2] - trajectory[i-1, 2]
            # 处理角度跨越
            while dyaw > np.pi:
                dyaw -= 2 * np.pi
            while dyaw < -np.pi:
                dyaw += 2 * np.pi
            yaw_rate = abs(dyaw) / dt
            if yaw_rate > self.config.max_yaw_rate:
                total_cost += (yaw_rate - self.config.max_yaw_rate) * 0.1
        
        return total_cost
    
    def _compute_boundary_cost(self, trajectory: np.ndarray) -> float:
        """
        计算边界代价
        """
        if self._lane_graph is None:
            return 0.0
        
        total_cost = 0.0
        
        for point in trajectory:
            local_pos = np.array([point[0], point[1]])
            dist = self._lane_graph.get_distance_to_lane_local(local_pos)
            
            if dist is not None and dist > self.config.max_lane_deviation:
                # 超出允许范围的距离
                excess = dist - self.config.max_lane_deviation
                total_cost += excess
        
        return total_cost
    
    def _compute_direction_cost(
        self,
        trajectory: np.ndarray,
        ego_prediction: Optional[np.ndarray]
    ) -> float:
        """
        v9.0: 计算方向代价
        
        惩罚 NPC 速度方向远离 ego 的轨迹
        
        Args:
            trajectory: NPC 轨迹 [T, 4]
            ego_prediction: ego 预测轨迹 [T, 4]
        
        Returns:
            direction_cost: 方向代价（0 表示朝向 ego，正值表示远离）
        """
        if trajectory is None or len(trajectory) < 1:
            return 0.0
        
        if ego_prediction is None or len(ego_prediction) < 1:
            return 0.0
        
        # NPC 最终状态
        npc_final = trajectory[-1]
        npc_pos = npc_final[:2]
        npc_yaw = npc_final[2]
        
        # NPC 速度方向 (HUGSIM: -sin(yaw), cos(yaw))
        npc_vel_dir = np.array([-np.sin(npc_yaw), np.cos(npc_yaw)])
        
        # ego 未来位置（约 1 秒后）
        future_idx = min(len(ego_prediction) - 1, 10)
        ego_target = ego_prediction[future_idx, :2]
        
        # 指向 ego 的方向
        to_ego = ego_target - npc_pos
        dist_to_ego = np.linalg.norm(to_ego)
        
        if dist_to_ego < 0.1:
            return 0.0
        
        to_ego_norm = to_ego / dist_to_ego
        
        # 方向一致性 (-1 到 1，1 表示完全同向)
        alignment = np.dot(npc_vel_dir, to_ego_norm)
        
        # 惩罚远离 ego 的轨迹
        # alignment = 1 (朝向 ego) -> penalty = 0
        # alignment = 0 (垂直) -> penalty = 0.5
        # alignment = -1 (远离 ego) -> penalty = 2
        penalty = max(0, -alignment + 0.5)
        
        return penalty
    
    def _predict_constant(self, state: np.ndarray, n_steps: int) -> np.ndarray:
        """匀速直行预测"""
        a, b, yaw, v = state[:4]
        trajectory = np.zeros((n_steps, 4))
        dt = 0.1
        
        for i in range(n_steps):
            trajectory[i] = [a, b, yaw, v]
            a = a - v * np.sin(yaw) * dt
            b = b + v * np.cos(yaw) * dt
        
        return trajectory

