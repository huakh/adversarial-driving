# -*- coding: utf-8 -*-
"""
optimized_adversarial_controller.py - 优化后的对抗控制器

核心设计原则（参考 优化对抗行为方案设计.md）：
1. 采用采样+优化范式 - 借鉴 AttackPlanner 的 SplinePlanner
2. 严格运动学约束 - 所有位置更新必须通过运动学公式
3. 硬边界约束 - 道路边界是不可违反的硬约束
4. 分层安全机制 - 规划层软约束 + 执行层硬约束

架构：
- TrajectorySampler: 基于 SplinePlanner 的轨迹采样
- TrajectoryEvaluator: 多目标轨迹评估
- KinematicExecutor: 严格运动学执行
- HardConstraintGuard: 硬约束保护

HUGSIM 接口兼容：
- 通过 getattr(agent_controller, model.controller)(**model.controller_args) 实例化
- 通过 controller.update(...) 调用，返回 torch.Tensor [a, b, yaw, v]
"""

import math
import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, Any, List, TYPE_CHECKING
from enum import Enum

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .trajectory_sampler import TrajectorySampler, StrategyInfo, BehaviorType
from .trajectory_evaluator import TrajectoryEvaluator, EvaluatorConfig
from .kinematic_executor import KinematicExecutor, KinematicLimits
from .hard_constraint_guard import HardConstraintGuard, GuardConfig
from .position_analyzer import PositionAnalyzer, RelativePosition
from .behavior_selector import BehaviorSelector, AdversarialBehavior, BehaviorPhase
from .constants import MIN_ADVERSARIAL_SPEED

if TYPE_CHECKING:
    from .lane_graph import LaneGraph
    from .multi_agent_coordinator import NPCRole


@dataclass
class ControllerConfig:
    """控制器配置"""
    # v18.0: 优化规划参数 - 提高响应速度
    planning_dt: float = 0.1       # 规划时间步长
    planning_horizon: float = 3.0  # v9.0: 从 2.0 增加到 3.0 秒 (更长的规划时域)
    attack_freq: int = 1           # v18.0: 从 2 改为 1 (每步都重规划，及时响应Ego变化)
    best_k: int = 5                # v9.0: 从 3 增加到 5 (更多候选轨迹)
    
    # 速度约束
    min_speed: float = 2.0
    max_speed: float = 50.0
    
    # v9.0: 放宽运动约束以允许更激进的对抗
    # v29.0: 进一步提高加速度，支持高速追赶
    max_accel: float = 8.0         # v29.0: 从 6.0 提高到 8.0 m/s²，支持激进追赶
    max_decel: float = 7.0         # v9.0: 从 6.0 增加到 7.0
    
    # v19.0: 转向约束放宽 - 支持侧方场景大角度转向
    # 原始0.5/0.6对于十字路口侧方追赶场景太慢
    max_yaw_rate: float = 0.8      # v19.0: 从 0.6 增加到 0.8 rad/s (约46度/s)


class OptimizedAdversarialController:
    """
    优化后的对抗控制器
    
    核心改进（相比现有 adversarial_controller.py）：
    1. 使用 SplinePlanner 采样轨迹，保证平滑连续
    2. 代价函数评估选择最优轨迹
    3. exec_traj 缓存机制，规划一次执行多步
    4. 严格运动学执行，禁止直接修改位置
    5. 硬约束保护作为最后防线
    
    HUGSIM 接口契约：
    - 通过 update() 方法调用
    - 返回 torch.Tensor [a, b, yaw, v]
    """
    
    def __init__(self, **controller_args):
        """
        初始化控制器
        
        Args:
            controller_args: 配置参数
                - initial_speed: float (GUI 可配置)
                - attack_freq: int (可选)
                - 其他参数使用默认值
        """
        # 从 GUI 获取的参数
        self.initial_speed = controller_args.get('initial_speed', 10.0)
        
        # 解析配置
        # v20.0: 统一默认值，确保每步重规划以实时响应Ego变化
        # v29.0: 提高max_accel到8.0，支持高速追赶
        self.config = ControllerConfig(
            planning_dt=controller_args.get('planning_dt', 0.1),
            planning_horizon=controller_args.get('planning_horizon', 3.0),  # v20.0: 从2.0增加到3.0
            attack_freq=controller_args.get('attack_freq', 1),  # v20.0: 统一为1（每步重规划）
            best_k=controller_args.get('best_k', 5),  # v20.0: 从3增加到5
            min_speed=controller_args.get('min_speed', 2.0),
            max_speed=controller_args.get('max_speed', 50.0),
            max_accel=controller_args.get('max_accel', 8.0),  # v29.0: 从6.0提高到8.0，支持激进追赶
            max_decel=controller_args.get('max_decel', 7.0),  # v20.0: 从6.0增加到7.0
            max_yaw_rate=controller_args.get('max_yaw_rate', 0.8)  # v20.0: 从0.5增加到0.8
        )
        
        # 初始化子模块
        self._sampler = TrajectorySampler(
            device='cpu',
            n_seg=20,
            attack_freq=self.config.attack_freq,
            best_k=self.config.best_k,
            min_speed=self.config.min_speed,
            max_speed=self.config.max_speed
        )
        
        self._evaluator = TrajectoryEvaluator(
            EvaluatorConfig(
                collision_threshold=2.0,
                max_lane_deviation=2.0,
                max_accel=self.config.max_accel,
                max_decel=self.config.max_decel,
                max_yaw_rate=self.config.max_yaw_rate,
                min_speed=self.config.min_speed,
                max_speed=self.config.max_speed
            )
        )
        
        self._executor = KinematicExecutor(
            KinematicLimits(
                max_accel=self.config.max_accel,
                max_decel=self.config.max_decel,
                max_yaw_rate=self.config.max_yaw_rate,
                min_speed=self.config.min_speed,
                max_speed=self.config.max_speed
            )
        )
        
        self._guard = HardConstraintGuard(
            GuardConfig(
                max_lane_deviation=2.0,
                npc_collision_threshold=3.5,
                ego_safety_distance=5.0,
                min_speed=self.config.min_speed
            ),
            self._executor
        )
        
        # 保留现有模块（用于行为选择）
        self._position_analyzer = PositionAnalyzer()
        self._behavior_selector = BehaviorSelector()
        
        # 状态
        self._lane_graph: Optional['LaneGraph'] = None
        self._current_behavior = AdversarialBehavior.NOMINAL
        self._current_phase = BehaviorPhase.NOMINAL
        
        # exec_traj 缓存（借鉴原生 AttackPlanner）
        self._exec_traj: Optional[np.ndarray] = None
        self._exec_pointer: int = 1
        
        # 主车状态历史
        self._ego_history: List = []
        self._last_ego_state: Optional[np.ndarray] = None
        
        # 多车协调角色
        self._assigned_role: Optional['NPCRole'] = None
        
        # 统计
        self._total_steps = 0
        self._replan_count = 0
        self._guard_actions = 0
    
    def update(
        self,
        state,  # torch.Tensor or np.ndarray [a, b, yaw, v]
        dt: float,
        ego_state,  # torch.Tensor or np.ndarray [a, b, yaw, v] 或 [a, b, height, yaw, v]
        ego_future,  # torch.Tensor or np.ndarray [T, 4]
        neighbors,  # torch.Tensor or np.ndarray [K, T, 4]
        timestamp: float,
        path,  # torch.Tensor or np.ndarray [N, 3] (可能为 None)
        unified_map  # UnifiedMap object (可能为 None)
    ):
        """
        更新控制器，返回下一状态
        
        HUGSIM 接口兼容方法
        
        Args:
            state: 当前NPC状态 [a, b, yaw, v]
            dt: 时间步长
            ego_state: 主车当前状态 [a, b, yaw, v] 或 [a, b, height, yaw, v]
            ego_future: 主车预测轨迹 [T, 4]
            neighbors: 邻居轨迹 [K, T, 4]
            timestamp: 当前仿真时间
            path: 路径点 [N, 3]
            unified_map: 地图对象
        
        Returns:
            next_state: torch.Tensor [a, b, yaw, v]
        """
        self._total_steps += 1
        
        # 转换为 numpy
        npc_state = self._to_numpy(state)
        ego_state_raw = self._to_numpy(ego_state)
        
        # 处理 ego_state 可能是 5 元素 [a, b, height, yaw, v] 的情况
        # 从 plan_adversarial.py 传入的格式可能是 ego_stats (5元素) 或 ego_stats[[0,1,3,4]] (4元素)
        if ego_state_raw is not None and len(ego_state_raw) >= 5:
            # [a, b, height, yaw, v] -> [a, b, yaw, v]
            ego_state_np = np.array([ego_state_raw[0], ego_state_raw[1], ego_state_raw[3], ego_state_raw[4]])
        elif ego_state_raw is not None:
            ego_state_np = ego_state_raw[:4]
        else:
            ego_state_np = None
        
        ego_future_np = self._to_numpy(ego_future) if ego_future is not None else None
        neighbors_np = self._to_numpy(neighbors) if neighbors is not None else None
        
        # 1. 位置分析 (v10.2: 传入 ego 预测轨迹以确定实际运动方向)
        position_info = self._position_analyzer.analyze(
            npc_state, ego_state_np, self._lane_graph, ego_future_np
        )
        
        # 2. 行为选择
        behavior_plan = self._behavior_selector.select(
            position_info=position_info,
            npc_state=npc_state,
            ego_state=ego_state_np,
            ego_prediction=ego_future_np,
            current_behavior=self._current_behavior,
            lane_graph=self._lane_graph,
            timestamp=timestamp,
            assigned_role=self._assigned_role
        )
        
        self._current_behavior = behavior_plan.behavior
        self._current_phase = behavior_plan.phase
        
        # #region agent log
        import json
        try:
            with open('/home/huakanghui/code/HUGSIM/.cursor/debug.log', 'a') as f:
                f.write(json.dumps({"hypothesisId": "C", "location": "optimized_adversarial_controller.py:update:after_select", "message": "控制器状态", "data": {"step": self._total_steps, "position": position_info.position.value, "longitudinal": float(position_info.longitudinal), "lateral": float(position_info.lateral), "distance": float(position_info.distance), "behavior": behavior_plan.behavior.value, "target_speed": float(behavior_plan.target_speed), "npc_yaw": float(npc_state[2]), "npc_v": float(npc_state[3]), "ego_yaw": float(ego_state_np[2]), "ego_v": float(ego_state_np[3])}, "timestamp": __import__('time').time()}) + '\n')
        except: pass
        # #endregion
        
        # 3. 判断是否需要重规划
        should_replan = self._should_replan(timestamp)
        
        # 4. 轨迹采样
        strategy = self._create_strategy(behavior_plan, ego_state_np)
        
        next_state, is_new_plan = self._sampler.sample(
            npc_state=npc_state,
            ego_state=ego_state_np,
            ego_prediction=ego_future_np,
            neighbors=neighbors_np,
            strategy=strategy,
            dt=self.config.planning_dt,
            new_plan=should_replan
        )
        
        if is_new_plan:
            self._replan_count += 1
        
        # 5. 运动学执行（确保符合约束）
        next_state = self._executor.execute_step(npc_state, next_state, dt)
        
        # 6. 硬约束保护
        # v20.0: 传递behavior_hint给Guard，用于调整约束敏感度
        # v26.0: 侧方转向场景使用特殊行为提示，获得更宽松的约束
        other_npcs = self._extract_other_npcs(neighbors_np)
        
        # v26.0: 根据位置确定是否是侧方转向场景
        # 侧方NPC（LEFT/RIGHT/LATERAL_APPROACH）需要更宽松的边界约束
        behavior_hint = self._current_behavior.value
        if position_info.position in (RelativePosition.LEFT, RelativePosition.RIGHT, RelativePosition.LATERAL_APPROACH):
            # 侧方场景：如果当前行为是追赶类的，使用 lateral_turn 提示
            if self._current_behavior in (AdversarialBehavior.CHASE, AdversarialBehavior.APPROACH):
                behavior_hint = 'lateral_turn'  # v26.0: 触发更宽松的边界约束
        
        next_state = self._guard.guard(
            proposed_state=next_state,
            current_state=npc_state,
            ego_state=ego_state_np,
            other_npcs=other_npcs,
            dt=dt,
            behavior_hint=behavior_hint,  # v20.0新增, v26.0增强
            timestamp=timestamp  # v20.0新增
        )
        
        if self._guard.had_violation():
            self._guard_actions += 1
        
        # 更新历史
        self._update_ego_history(ego_state_np, timestamp)
        
        # 返回 torch.Tensor
        return self._to_tensor(next_state)
    
    def _should_replan(self, timestamp: float) -> bool:
        """
        判断是否应该重规划
        
        条件：
        1. 按 attack_freq 周期重规划
        2. 或缓存轨迹用完
        3. 或主车有显著响应
        """
        # 周期重规划
        if self._total_steps % self.config.attack_freq == 0:
            return True
        
        # 缓存轨迹用完
        if self._sampler.exec_traj is None:
            return True
        if self._sampler.exec_pointer >= len(self._sampler.exec_traj):
            return True
        
        # 主车显著响应
        if self._detect_ego_response():
            return True
        
        return False
    
    def _detect_ego_response(self) -> bool:
        """
        检测主车响应
        
        v18.0: 降低检测阈值，更敏感地响应Ego的速度变化
        """
        if self._last_ego_state is None or len(self._ego_history) < 2:
            return False
        
        current = self._ego_history[-1][1]
        prev = self._ego_history[-2][1]
        dt = self._ego_history[-1][0] - self._ego_history[-2][0]
        
        if dt <= 0:
            return False
        
        # 速度变化
        dv = current[3] - prev[3]
        accel = dv / dt
        if abs(accel) > 1.0:  # v18.0: 从 2.0 降低到 1.0 (更敏感检测)
            return True
        
        # 航向变化
        dyaw = abs(self._normalize_angle(current[2] - prev[2]))
        if dyaw > 0.08:  # v18.0: 从 0.1 降低到 0.08 (约 4.6 度)
            return True
        
        return False
    
    def _create_strategy(self, behavior_plan, ego_state: np.ndarray) -> StrategyInfo:
        """
        根据行为计划创建策略信息
        
        v9.0: 根据距离和行为动态调整规划参数
        """
        behavior_map = {
            AdversarialBehavior.CHASE: BehaviorType.CHASE,
            AdversarialBehavior.FOLLOW_CLOSE: BehaviorType.FOLLOW_CLOSE,
            AdversarialBehavior.CUTIN: BehaviorType.CUTIN,
            AdversarialBehavior.BRAKE: BehaviorType.BRAKE,
            AdversarialBehavior.SQUEEZE: BehaviorType.SQUEEZE,
            AdversarialBehavior.BLOCK: BehaviorType.BLOCK,
            AdversarialBehavior.NOMINAL: BehaviorType.NOMINAL,
            AdversarialBehavior.APPROACH: BehaviorType.APPROACH
        }
        
        behavior_type = behavior_map.get(
            behavior_plan.behavior, BehaviorType.NOMINAL
        )
        
        # v9.0: 根据行为动态调整规划时域
        time_horizon = self.config.planning_horizon
        if behavior_type in (BehaviorType.CHASE, BehaviorType.APPROACH):
            # 追赶时使用更长的规划时域
            time_horizon = 4.0
        elif behavior_type == BehaviorType.CUTIN:
            # 别车时使用中等时域
            time_horizon = 3.0
        
        # v9.0: 根据紧迫度调整目标速度
        target_speed = behavior_plan.target_speed
        if behavior_plan.urgency > 0.8:
            # 高紧迫度时提高速度
            target_speed *= 1.2
        
        return StrategyInfo(
            primary_behavior=behavior_type,
            time_horizon=time_horizon,
            target_speed=target_speed,
            urgency=behavior_plan.urgency
        )
    
    def _extract_other_npcs(self, neighbors: Optional[np.ndarray]) -> List[np.ndarray]:
        """从邻居数据中提取其他NPC当前状态"""
        if neighbors is None or len(neighbors) == 0:
            return []
        
        # neighbors 格式: [K, T, 4]
        # 提取每个邻居的第一个时间步（当前状态）
        return [neighbors[i, 0, :] for i in range(len(neighbors))]
    
    def _update_ego_history(self, ego_state: np.ndarray, timestamp: float):
        """更新主车历史"""
        self._last_ego_state = ego_state.copy()
        self._ego_history.append((timestamp, ego_state.copy()))
        
        # 只保留最近 2 秒
        while len(self._ego_history) > 0 and timestamp - self._ego_history[0][0] > 2.0:
            self._ego_history.pop(0)
    
    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """归一化角度到 [-π, π]"""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    # === HUGSIM 兼容接口 ===
    
    def set_lane_graph(self, lane_graph: 'LaneGraph'):
        """注入车道图"""
        self._lane_graph = lane_graph
        self._evaluator.set_lane_graph(lane_graph)
        self._guard.set_lane_graph(lane_graph)
        if hasattr(self._sampler, 'set_lane_graph'):
            self._sampler.set_lane_graph(lane_graph)
    
    def set_role(self, role: 'NPCRole'):
        """设置多车协调角色"""
        self._assigned_role = role
    
    def get_role(self) -> Optional['NPCRole']:
        """获取角色"""
        return self._assigned_role
    
    def get_phase(self) -> str:
        """获取当前阶段"""
        return self._current_phase.value
    
    def get_current_behavior(self) -> str:
        """获取当前行为"""
        return self._current_behavior.value
    
    def reset(self):
        """重置控制器"""
        self._sampler.reset()
        self._current_behavior = AdversarialBehavior.NOMINAL
        self._current_phase = BehaviorPhase.NOMINAL
        self._ego_history.clear()
        self._last_ego_state = None
        self._total_steps = 0
        self._replan_count = 0
        self._guard_actions = 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        sampler_stats = self._sampler.get_statistics()
        return {
            'total_steps': self._total_steps,
            'replan_count': self._replan_count,
            'guard_actions': self._guard_actions,
            'current_behavior': self._current_behavior.value,
            'current_phase': self._current_phase.value,
            'sampler_fallback_rate': sampler_stats.get('fallback_rate', 0)
        }
    
    # === 工具方法 ===
    
    @staticmethod
    def _to_numpy(tensor) -> np.ndarray:
        """转换为 numpy"""
        if tensor is None:
            return None
        if HAS_TORCH and isinstance(tensor, torch.Tensor):
            return tensor.detach().cpu().numpy()
        return np.asarray(tensor)
    
    @staticmethod
    def _to_tensor(array: np.ndarray):
        """转换为 torch.Tensor"""
        if HAS_TORCH:
            return torch.from_numpy(array).float()
        return array

