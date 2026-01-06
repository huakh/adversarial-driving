# -*- coding: utf-8 -*-
"""
对抗控制器主模块 (AdversarialController)

职责：整合所有子模块，提供HUGSIM兼容的控制器接口
- 位置分析 → 行为选择 → 轨迹生成 → 安全检查
- HUGSIM接口兼容
- 主车响应适应
- 兜底行为

Requirements: 13.1, 13.2, 13.3, 14.1, 15.1-15.4
"""

from typing import Optional, Dict, Any, TYPE_CHECKING
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .position_analyzer import PositionAnalyzer, PositionInfo, RelativePosition
from .behavior_selector import BehaviorSelector, AdversarialBehavior, BehaviorPlan, BehaviorPhase
from .trajectory_generator import TrajectoryGenerator, Trajectory, PhysicsConstraints
from .multi_agent_coordinator import NPCRole
from .road_boundary_estimator import RoadBoundaryEstimator

if TYPE_CHECKING:
    from .lane_graph import LaneGraph


class AdversarialController:
    """
    对抗车辆控制器
    
    HUGSIM兼容的控制器接口，整合所有子模块实现对抗行为。
    
    接口契约 (from sim/utils/plan.py):
    - 通过 getattr(agent_controller, model.controller)(**model.controller_args) 实例化
    - 通过 controller.update(...) 调用，返回 torch.Tensor [a, b, yaw, v]
    """
    
    # 重新评估间隔
    REEVALUATION_INTERVAL = 0.5  # 秒
    
    def __init__(self, **controller_args):
        """
        初始化控制器
        
        Args:
            controller_args: 配置参数，包含:
                - initial_speed: float (GUI唯一需要的参数)
                - (其他参数自动配置)
        """
        # 从GUI获取的参数
        self.initial_speed = controller_args.get('initial_speed', 10.0)
        
        # 初始化子模块
        self._position_analyzer = PositionAnalyzer()
        self._behavior_selector = BehaviorSelector()
        self._trajectory_generator = TrajectoryGenerator()
        
        # 状态
        self._lane_graph: Optional['LaneGraph'] = None
        self._boundary_estimator: Optional[RoadBoundaryEstimator] = None
        self._current_behavior = AdversarialBehavior.NOMINAL
        self._current_phase = BehaviorPhase.NOMINAL
        self._current_trajectory: Optional[Trajectory] = None
        self._trajectory_index = 0
        
        # 主车状态历史 (用于检测响应)
        self._ego_history: list = []
        self._last_ego_state: Optional[np.ndarray] = None
        self._last_evaluation_time = 0.0
        
        # 安全护盾反馈
        self._shield_actions: list = []
        
        # === vNext: 多车协调角色 ===
        self._assigned_role: Optional[NPCRole] = None
        
        # v8.2: 空间约束 (由MultiAgentCoordinator设置)
        self._spatial_constraint: Optional[dict] = None
        
        # 统计
        self._total_steps = 0
        self._fallback_count = 0
    
    def update(
        self,
        state,  # torch.Tensor or np.ndarray [a, b, yaw, v]
        dt: float,
        ego_state,  # torch.Tensor or np.ndarray [a, b, yaw, v]
        ego_future,  # torch.Tensor or np.ndarray [T, 4]
        neighbors,  # torch.Tensor or np.ndarray [K, T, 4]
        timestamp: float,
        path,  # torch.Tensor or np.ndarray [N, 3]
        unified_map  # UnifiedMap object
    ):
        """
        更新控制器，返回下一状态
        
        Args:
            state: 当前NPC状态 [a, b, yaw, v]
            dt: 时间步长 (通常0.2s)
            ego_state: 主车当前状态 [a, b, yaw, v]
            ego_future: 主车预测轨迹 [T, 4]
            neighbors: 邻居轨迹 [K, T, 4]
            timestamp: 当前仿真时间
            path: 路径点 [N, 3]
            unified_map: 地图对象
            
        Returns:
            next_state: torch.Tensor [a, b, yaw, v]
        """
        self._total_steps += 1
        
        # 转换为numpy
        npc_state = self._to_numpy(state)
        ego_state_np = self._to_numpy(ego_state)
        ego_future_np = self._to_numpy(ego_future) if ego_future is not None else None
        
        # 1. 位置分析
        position_info = self._position_analyzer.analyze(
            npc_state, ego_state_np, self._lane_graph
        )
        
        # 2. 检测主车响应，决定是否重新评估
        ego_response = self._detect_ego_response(ego_state_np, timestamp)
        should_reevaluate = (
            ego_response or 
            self._behavior_selector.should_reevaluate(timestamp, self.REEVALUATION_INTERVAL) or
            self._current_trajectory is None or
            self._trajectory_index >= self._current_trajectory.length - 1
        )
        
        # 3. 行为选择 (考虑多车协调角色)
        if should_reevaluate:
            behavior_plan = self._behavior_selector.select(
                position_info=position_info,
                npc_state=npc_state,
                ego_state=ego_state_np,
                ego_prediction=ego_future_np,
                current_behavior=self._current_behavior,
                lane_graph=self._lane_graph,
                timestamp=timestamp,
                assigned_role=self._assigned_role  # vNext: 传递协调角色
            )
            
            self._current_behavior = behavior_plan.behavior
            self._current_phase = behavior_plan.phase
            
            # 4. 轨迹生成
            self._current_trajectory = self._trajectory_generator.generate(
                npc_state=npc_state,
                behavior_plan=behavior_plan,
                ego_state=ego_state_np,
                ego_prediction=ego_future_np,
                lane_graph=self._lane_graph,
                horizon=4.0,
                dt=dt
            )
            self._trajectory_index = 0
            
            # 5. 检查轨迹有效性，必要时兜底
            if not self._current_trajectory.is_valid:
                self._fallback_to_nominal(npc_state, ego_state_np, dt)
        
        # 6. 获取下一状态
        next_state = self._get_next_state(npc_state, dt)
        
        # 更新主车历史
        self._update_ego_history(ego_state_np, timestamp)
        
        # 返回torch.Tensor
        return self._to_tensor(next_state)
    
    def _detect_ego_response(self, ego_state: np.ndarray, timestamp: float) -> bool:
        """
        检测主车响应
        
        检测主车是否有显著的状态变化:
        - 加速 (加速度 > 1.5 m/s²)
        - 减速 (减速度 > 2 m/s²)
        - 变道 (横向位移 > 0.3m 或航向变化)
        
        关键要求: 当主车响应时，NPC应重新评估策略以继续对抗
        """
        if self._last_ego_state is None:
            return False
        
        # 计算速度变化
        dv = ego_state[3] - self._last_ego_state[3]
        # v8.1: 使用历史记录计算实际dt，而不是硬编码
        if len(self._ego_history) >= 2:
            dt = self._ego_history[-1][0] - self._ego_history[-2][0]
            dt = max(dt, 0.1)  # 避免除零，最小0.1秒
        else:
            dt = 0.25  # 默认时间步长（HUGSIM通常使用0.25s）
        accel = dv / dt if dt > 0 else 0
        
        # 计算横向位移 (HUGSIM坐标系)
        da = ego_state[0] - self._last_ego_state[0]
        db = ego_state[1] - self._last_ego_state[1]
        yaw = ego_state[2]
        # HUGSIM中，横向（左）向量是 (-cos(yaw), -sin(yaw))
        lateral_disp = abs(-da * np.cos(yaw) - db * np.sin(yaw))
        
        # 计算航向变化
        yaw_change = abs(self._normalize_angle(ego_state[2] - self._last_ego_state[2]))
        
        # 检测显著变化 (降低阈值以更快响应)
        if abs(accel) > 1.5:  # 显著加减速
            return True
        if lateral_disp > 0.3:  # 显著横向移动 (更敏感)
            return True
        if yaw_change > 0.05:  # 航向变化 > 3度
            return True
        
        # 检测历史趋势: 主车是否在持续变道
        if len(self._ego_history) >= 3:
            # 计算最近1秒的横向累积位移
            total_lateral = 0.0
            for i in range(1, min(5, len(self._ego_history))):
                prev = self._ego_history[-i-1][1]
                curr = self._ego_history[-i][1]
                da_hist = curr[0] - prev[0]
                db_hist = curr[1] - prev[1]
                yaw_hist = curr[2]
                total_lateral += abs(-da_hist * np.cos(yaw_hist) - db_hist * np.sin(yaw_hist))
            
            if total_lateral > 0.8:  # 累积横向位移较大
                return True
        
        return False
    
    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """将角度归一化到 [-π, π]"""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def _update_ego_history(self, ego_state: np.ndarray, timestamp: float):
        """更新主车状态历史"""
        self._last_ego_state = ego_state.copy()
        self._ego_history.append((timestamp, ego_state.copy()))
        
        # 只保留最近2秒的历史
        while len(self._ego_history) > 0 and timestamp - self._ego_history[0][0] > 2.0:
            self._ego_history.pop(0)
    
    def _fallback_to_nominal(self, npc_state: np.ndarray, ego_state: np.ndarray, dt: float):
        """
        智能兜底 - 根据角色保持对抗意图
        
        修复: 不再简单使用NOMINAL (匹配ego速度)，而是根据角色选择合适的兜底行为
        """
        self._fallback_count += 1
        
        # 根据角色选择兜底速度
        ego_v = ego_state[3]
        
        if self._assigned_role is not None:
            from .multi_agent_coordinator import NPCRole
            if self._assigned_role == NPCRole.BLOCKER:
                # BLOCKER兜底: 保持低速阻挡
                target_speed = max(ego_v - 3.0, 2.0)
                self._current_behavior = AdversarialBehavior.BLOCK
            elif self._assigned_role == NPCRole.CHASER:
                # CHASER兜底: 保持追赶
                target_speed = min(ego_v + 3.0, 12.0)
                self._current_behavior = AdversarialBehavior.CHASE
            else:
                # SQUEEZER等其他角色: 匹配速度
                target_speed = ego_v
                self._current_behavior = AdversarialBehavior.NOMINAL
        else:
            target_speed = ego_v
            self._current_behavior = AdversarialBehavior.NOMINAL
        
        self._current_phase = BehaviorPhase.NOMINAL
        
        # 生成简单的直线轨迹
        behavior_plan = BehaviorPlan(
            behavior=self._current_behavior,
            phase=BehaviorPhase.NOMINAL,
            target_lane=None,
            target_speed=target_speed,
            urgency=0.3,
            next_behaviors=[]
        )
        
        self._current_trajectory = self._trajectory_generator.generate(
            npc_state=npc_state,
            behavior_plan=behavior_plan,
            ego_state=ego_state,
            ego_prediction=None,
            lane_graph=self._lane_graph,
            horizon=4.0,
            dt=dt
        )
        self._trajectory_index = 0
    
    def _get_next_state(self, current_state: np.ndarray, dt: float) -> np.ndarray:
        """获取下一状态"""
        if self._current_trajectory is None or self._current_trajectory.length == 0:
            # 无轨迹，保持当前状态
            return current_state
        
        # 获取轨迹上的下一点
        if self._trajectory_index < self._current_trajectory.length:
            next_state = self._current_trajectory.waypoints[self._trajectory_index]
            self._trajectory_index += 1
            return next_state
        else:
            # 轨迹结束，返回最后一点
            return self._current_trajectory.waypoints[-1]
    
    def get_phase(self) -> str:
        """
        返回当前行为阶段
        
        用于碰撞解决优先级判断
        """
        return self._current_phase.value
    
    def notify_shield_action(self, action_type: str, timestamp: float):
        """
        接收安全护盾反馈
        
        当全局安全护盾修改了此车辆的轨迹时调用
        """
        self._shield_actions.append((timestamp, action_type))
        
        # 如果被护盾干预，可能需要重新规划
        if action_type in ('collision_avoidance', 'boundary_correction'):
            # 标记需要重新评估
            self._last_evaluation_time = 0.0
    
    def set_lane_graph(self, lane_graph: 'LaneGraph'):
        """
        注入车道图
        
        由HUGSIM planner在初始化时调用
        """
        self._lane_graph = lane_graph
        # v8.0: 同时注入到TrajectoryGenerator用于边界约束
        if hasattr(self._trajectory_generator, 'set_lane_graph'):
            self._trajectory_generator.set_lane_graph(lane_graph)
    
    def set_boundary_estimator(self, estimator: RoadBoundaryEstimator):
        """
        注入道路边界估计器 (无HD地图时使用)
        
        由HUGSIM planner在初始化时调用
        """
        self._boundary_estimator = estimator
        self._trajectory_generator.set_boundary_estimator(estimator)
    
    def set_role(self, role: NPCRole):
        """
        设置多车协调角色
        
        由MultiAgentCoordinator分配，用于协调多个NPC的对抗行为:
        - BLOCKER: 主要阻挡车辆 (前方制动/堵路)
        - SQUEEZER: 侧方挤压车辆 (阻止变道)
        - CHASER: 后方追赶车辆 (施加压力)
        - NOMINAL: 正常驾驶
        """
        self._assigned_role = role
    
    def get_role(self) -> Optional[NPCRole]:
        """获取当前分配的角色"""
        return self._assigned_role
    
    def set_spatial_constraint(self, constraint: dict):
        """
        v8.2: 设置空间约束
        
        由MultiAgentCoordinator计算，用于确保NPC轨迹不相交:
        - target_zone: 目标区域 (ahead/left/right/behind)
        - avoid_zones: 需要避开的区域 (其他NPC)
        - min_distance: 最小安全距离
        
        这些约束会传递给TrajectoryGenerator用于轨迹规划
        """
        self._spatial_constraint = constraint
    
    def get_spatial_constraint(self) -> Optional[dict]:
        """获取当前空间约束"""
        return self._spatial_constraint
    
    def get_current_behavior(self) -> str:
        """获取当前行为类型"""
        return self._current_behavior.value
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'total_steps': self._total_steps,
            'fallback_count': self._fallback_count,
            'current_behavior': self._current_behavior.value,
            'current_phase': self._current_phase.value,
            'shield_actions': len(self._shield_actions)
        }
    
    def reset(self):
        """重置控制器状态"""
        self._behavior_selector.reset()
        self._current_behavior = AdversarialBehavior.NOMINAL
        self._current_phase = BehaviorPhase.NOMINAL
        self._current_trajectory = None
        self._trajectory_index = 0
        self._ego_history.clear()
        self._last_ego_state = None
        self._last_evaluation_time = 0.0
        self._shield_actions.clear()
        self._total_steps = 0
        self._fallback_count = 0
    
    @staticmethod
    def _to_numpy(tensor) -> np.ndarray:
        """转换为numpy数组"""
        if tensor is None:
            return None
        if HAS_TORCH and isinstance(tensor, torch.Tensor):
            return tensor.detach().cpu().numpy()
        return np.asarray(tensor)
    
    @staticmethod
    def _to_tensor(array: np.ndarray):
        """转换为torch.Tensor"""
        if HAS_TORCH:
            return torch.from_numpy(array).float()
        return array
