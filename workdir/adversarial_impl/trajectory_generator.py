# -*- coding: utf-8 -*-
"""轨迹生成模块 (TrajectoryGenerator)

职责：为各种对抗行为生成物理合规的轨迹
- CHASE: 加速追赶轨迹
- FOLLOW_CLOSE: 贴近跟随轨迹
- CUTIN: 别车轨迹 (多项式变道)
- BRAKE: 减速轨迹
- SQUEEZE: 侧方挤压轨迹
- BLOCK: 阻挡轨迹
- NOMINAL: IDM跟驰轨迹

Requirements: 9.1, 9.2, 9.3, 9.4, 9.5

重要：HUGSIM坐标系约定：
- a轴：横向，a -= v * sin(yaw) * dt
- b轴：纵向，b += v * cos(yaw) * dt
- yaw=0时，车辆朝向b轴正方向（前进方向）
"""

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
import numpy as np

from .behavior_selector import AdversarialBehavior, BehaviorPlan
from .road_boundary_estimator import RoadBoundaryEstimator

if TYPE_CHECKING:
    from .lane_graph import LaneGraph


@dataclass
class PhysicsConstraints:
    """物理约束参数"""
    max_accel: float = 5.0          # 最大加速度 (m/s²)
    max_decel: float = 6.0          # 最大减速度 (m/s²)
    max_speed: float = 50.0         # 最大速度 (m/s)
    min_speed: float = 2.0          # 最小速度 (m/s, 阻挡时)
    max_steer_rate: float = 0.5     # 最大转向角速度 (rad/s)
    max_lateral_accel: float = 4.0  # 最大横向加速度 (m/s²)
    lane_width: float = 3.5         # 车道宽度 (m)


@dataclass
class Trajectory:
    """轨迹数据结构"""
    waypoints: np.ndarray           # [T, 4] - x, y, yaw, v
    dt: float                       # 时间步长 (s)
    is_valid: bool                  # 轨迹是否有效
    behavior: AdversarialBehavior   # 对应的行为类型
    
    @property
    def duration(self) -> float:
        """轨迹总时长"""
        return (len(self.waypoints) - 1) * self.dt if len(self.waypoints) > 0 else 0.0
    
    @property
    def length(self) -> int:
        """轨迹点数"""
        return len(self.waypoints)
    
    def get_state_at(self, t: float) -> Optional[np.ndarray]:
        """获取指定时刻的状态"""
        if t < 0 or t > self.duration:
            return None
        idx = int(t / self.dt)
        idx = min(idx, len(self.waypoints) - 1)
        return self.waypoints[idx]


class TrajectoryGenerator:
    """
    轨迹生成器
    
    为各种对抗行为生成物理合规的轨迹。
    所有轨迹都满足物理约束（加速度、速度、转向率）。
    """
    
    def __init__(
        self,
        max_accel: float = 5.0,
        max_decel: float = 6.0,
        max_speed: float = 50.0,
        min_speed: float = 2.0,
        max_steer_rate: float = 0.5,
        lane_width: float = 3.5
    ):
        """
        初始化轨迹生成器
        
        Args:
            max_accel: 最大加速度 (m/s²)
            max_decel: 最大减速度 (m/s²)
            max_speed: 最大速度 (m/s)
            min_speed: 最小速度 (m/s)
            max_steer_rate: 最大转向角速度 (rad/s)
            lane_width: 车道宽度 (m)
        """
        self.constraints = PhysicsConstraints(
            max_accel=max_accel,
            max_decel=max_decel,
            max_speed=max_speed,
            min_speed=min_speed,
            max_steer_rate=max_steer_rate,
            lane_width=lane_width
        )
        
        # 道路边界估计器 (无HD地图时使用)
        self._boundary_estimator: Optional[RoadBoundaryEstimator] = None
        # v8.0: 车道图 (有HD地图时使用)
        self._lane_graph: Optional['LaneGraph'] = None
    
    def _clamp_to_road(
        self, 
        a: float, 
        b: float, 
        lane_graph: Optional['LaneGraph'],
        yaw: float = 0.0
    ) -> tuple:
        """
        v8.13: 硬约束 - 将位置强制约束在道路范围内
        
        这是不可协商的硬约束！车辆必须始终在道路内。
        
        Args:
            a, b: 当前本地坐标
            lane_graph: 车道图 (优先使用)
            yaw: 航向 (用于boundary_estimator fallback)
        
        Returns:
            (clamped_a, clamped_b): 约束后的坐标
        """
        # 硬约束：最大允许偏离车道中心的距离
        # 车道宽度3.5m，允许偏离半个车道宽度 = 1.75m
        # 加上一点余量，使用2.0m作为硬边界
        MAX_LANE_DEVIATION = 2.0
        
        # 优先使用LaneGraph
        if lane_graph is not None and hasattr(lane_graph, 'get_distance_to_lane_local'):
            local_pos = np.array([a, b])
            lane_dist = lane_graph.get_distance_to_lane_local(local_pos)
            
            if lane_dist is not None and lane_dist > MAX_LANE_DEVIATION:
                # 超出道路边界！强制拉回
                nearest_point = lane_graph.get_nearest_lane_point_local(local_pos)
                if nearest_point is not None:
                    # 计算从当前点到最近车道点的向量
                    da = nearest_point[0] - a
                    db = nearest_point[1] - b
                    dist_to_lane = np.sqrt(da**2 + db**2)
                    
                    if dist_to_lane > 0.1:
                        # 将点拉回到距离车道中心MAX_LANE_DEVIATION的位置
                        pull_amount = dist_to_lane - MAX_LANE_DEVIATION
                        if pull_amount > 0:
                            scale = pull_amount / dist_to_lane
                            a = a + da * scale
                            b = b + db * scale
            return a, b
        
        # Fallback: 使用RoadBoundaryEstimator
        if self._boundary_estimator is not None:
            if not self._boundary_estimator.is_within_road(a, b, yaw, margin=MAX_LANE_DEVIATION):
                a, b = self._boundary_estimator.constrain_position(a, b, yaw)
        
        return a, b
    
    def set_boundary_estimator(self, estimator: RoadBoundaryEstimator):
        """设置道路边界估计器"""
        self._boundary_estimator = estimator
        print("[TrajectoryGenerator] Boundary estimator set")
    
    def set_lane_graph(self, lane_graph: 'LaneGraph'):
        """
        v8.0: 设置车道图
        
        用于轨迹生成时的边界约束检查
        """
        self._lane_graph = lane_graph
        print("[TrajectoryGenerator] LaneGraph set for boundary checking")
    
    def generate(
        self,
        npc_state: np.ndarray,
        behavior_plan: BehaviorPlan,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        lane_graph: Optional['LaneGraph'],
        horizon: float = 4.0,
        dt: float = 0.1
    ) -> Trajectory:
        """
        生成轨迹
        
        Args:
            npc_state: NPC当前状态 [x, y, yaw, v]
            behavior_plan: 行为计划
            ego_state: 主车当前状态 [x, y, yaw, v]
            ego_prediction: 主车预测轨迹 [T, 4]
            lane_graph: 车道图
            horizon: 规划时域 (s)
            dt: 时间步长 (s)
            
        Returns:
            Trajectory: 生成的轨迹
        """
        behavior = behavior_plan.behavior
        
        # 根据行为类型选择生成方法
        generators = {
            AdversarialBehavior.CHASE: self._generate_chase,
            AdversarialBehavior.FOLLOW_CLOSE: self._generate_follow_close,
            AdversarialBehavior.CUTIN: self._generate_cutin,
            AdversarialBehavior.BRAKE: self._generate_brake,
            AdversarialBehavior.SQUEEZE: self._generate_squeeze,
            AdversarialBehavior.BLOCK: self._generate_block,
            AdversarialBehavior.NOMINAL: self._generate_nominal
        }
        
        generator = generators.get(behavior, self._generate_nominal)
        
        try:
            waypoints = generator(
                npc_state, behavior_plan, ego_state, ego_prediction, 
                lane_graph, horizon, dt
            )
            
            # v8.1: 应用道路边界约束
            # LaneGraph现在支持本地坐标查询（内部自动转换）
            if lane_graph is not None and hasattr(lane_graph, 'get_nearest_lane_point_local'):
                waypoints = self._apply_lane_graph_constraints_v81(waypoints, lane_graph)
            elif self._boundary_estimator is not None:
                waypoints = self._apply_boundary_constraints(waypoints, ego_state)
            
            # 验证物理约束
            is_valid = self._validate_constraints(waypoints, dt)
            
            # v8.1: 边界验证（使用正确的坐标转换）
            if is_valid:
                if lane_graph is not None and hasattr(lane_graph, 'get_distance_to_lane_local'):
                    is_valid = self._validate_lane_graph_constraints_v81(waypoints, lane_graph)
                elif self._boundary_estimator is not None:
                    is_valid = self._validate_boundary_constraints(waypoints)
            
            return Trajectory(
                waypoints=waypoints,
                dt=dt,
                is_valid=is_valid,
                behavior=behavior
            )
        except Exception as e:
            # 生成失败，返回无效轨迹
            return Trajectory(
                waypoints=np.array([[*npc_state[:4]]]),
                dt=dt,
                is_valid=False,
                behavior=behavior
            )
    
    def _generate_chase(
        self,
        npc_state: np.ndarray,
        behavior_plan: BehaviorPlan,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        lane_graph: Optional['LaneGraph'],
        horizon: float,
        dt: float
    ) -> np.ndarray:
        """
        生成追赶轨迹 - 包含转向逻辑以追向ego
        
        v8.0: 提高最大追赶速度以更有效地追赶
        """
        n_steps = int(horizon / dt)
        waypoints = np.zeros((n_steps, 4))
        
        a, b, yaw, v = npc_state[:4]
        ego_a, ego_b, ego_yaw, ego_v = ego_state[:4]
        
        # v8.0: 提高最大追赶速度，确保能追上高速行驶的ego
        target_v = min(behavior_plan.target_speed, max(ego_v + 5.0, 15.0))
        
        for i in range(n_steps):
            # v8.2: 使用ego_prediction获取ego预测位置（如果可用）
            if ego_prediction is not None and len(ego_prediction) > 0:
                # v8.12: 修复pred_dt与实际dt不匹配的问题
                # ego_prediction使用与轨迹生成相同的dt，不是0.1
                pred_dt = dt  # 使用相同的时间步长
                target_time = i * dt
                pred_idx = int(target_time / pred_dt)
                pred_idx = min(pred_idx, len(ego_prediction) - 1)
                ego_pred = ego_prediction[pred_idx]
                ego_a, ego_b = ego_pred[0], ego_pred[1]
            else:
                # 简单线性预测作为备用
                ego_a = ego_a - ego_v * np.sin(ego_yaw) * dt
                ego_b = ego_b + ego_v * np.cos(ego_yaw) * dt
            
            # 计算到ego的方向 (HUGSIM坐标系)
            da = ego_a - a
            db = ego_b - b
            dist = np.sqrt(da**2 + db**2)
            
            if dist > 1.0:  # 避免除零
                # 目标航向: 朝向ego (HUGSIM: yaw = arctan2(-da, db))
                target_yaw = np.arctan2(-da, db)
                yaw_diff = self._normalize_angle(target_yaw - yaw)
                
                # 限制转向率
                max_yaw_change = self.constraints.max_steer_rate * dt
                yaw_change = np.clip(yaw_diff, -max_yaw_change, max_yaw_change)
                yaw = yaw + yaw_change
            
            # 加速到目标速度
            if v < target_v:
                accel = min(self.constraints.max_accel, (target_v - v) / dt)
            else:
                accel = 0.0
            
            # 限制加速度
            accel = np.clip(accel, -self.constraints.max_decel, self.constraints.max_accel)
            
            # 更新速度
            v = np.clip(v + accel * dt, self.constraints.min_speed, target_v)
            
            # 更新位置 (HUGSIM坐标系: a -= v*sin(yaw), b += v*cos(yaw))
            a = a - v * np.sin(yaw) * dt
            b = b + v * np.cos(yaw) * dt
            
            # v8.13: 硬约束 - 强制保持在道路范围内
            a, b = self._clamp_to_road(a, b, lane_graph, yaw)
            
            waypoints[i] = [a, b, yaw, v]
        
        return waypoints
    
    def _generate_follow_close(
        self,
        npc_state: np.ndarray,
        behavior_plan: BehaviorPlan,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        lane_graph: Optional['LaneGraph'],
        horizon: float,
        dt: float
    ) -> np.ndarray:
        """
        生成贴近跟随轨迹
        
        v8.0: 更积极的跟随行为，更快缩小距离
        """
        n_steps = int(horizon / dt)
        waypoints = np.zeros((n_steps, 4))
        
        a, b, yaw, v = npc_state[:4]
        ego_a, ego_b, ego_yaw, ego_v = ego_state[:4]
        
        # 目标: 保持在主车后方2-3m (更贴近)
        target_gap = 3.0
        
        for i in range(n_steps):
            # v8.2: 使用ego_prediction获取ego预测位置
            if ego_prediction is not None and len(ego_prediction) > 0:
                # v8.12: 使用与轨迹生成相同的dt
                pred_dt = dt
                target_time = i * dt
                pred_idx = int(target_time / pred_dt)
                pred_idx = min(pred_idx, len(ego_prediction) - 1)
                ego_pred = ego_prediction[pred_idx]
                ego_a, ego_b = ego_pred[0], ego_pred[1]
                if len(ego_pred) > 3:
                    ego_v = ego_pred[3]
            else:
                ego_a = ego_a - ego_v * np.sin(ego_yaw) * dt
                ego_b = ego_b + ego_v * np.cos(ego_yaw) * dt
            
            # 计算到主车的距离 (在HUGSIM坐标系中)
            da = ego_a - a
            db = ego_b - b
            dist = np.sqrt(da**2 + db**2)
            
            # v8.0: 更积极的速度调整以缩小距离
            gap_error = dist - target_gap
            if gap_error > 2.0:  # 距离过远，积极追赶
                target_v = ego_v + min(3.0, gap_error * 0.5)  # 最多+3m/s
            elif gap_error > 0.5:
                target_v = ego_v + 1.5  # 稍快，缩小距离
            elif gap_error < -1.0:
                target_v = max(ego_v - 2.0, self.constraints.min_speed)  # 稍慢
            else:
                target_v = ego_v  # 保持
            
            # 计算加速度
            accel = np.clip((target_v - v) / dt, -self.constraints.max_decel, self.constraints.max_accel)
            
            # 更新速度
            v = np.clip(v + accel * dt, self.constraints.min_speed, self.constraints.max_speed)
            
            # HUGSIM坐标系下的航向调整
            if dist > 0.1:
                target_yaw = np.arctan2(-da, db)
                yaw_diff = self._normalize_angle(target_yaw - yaw)
                yaw += np.clip(yaw_diff, -self.constraints.max_steer_rate * dt, 
                              self.constraints.max_steer_rate * dt)
            
            # 更新位置 (HUGSIM坐标系)
            a = a - v * np.sin(yaw) * dt
            b = b + v * np.cos(yaw) * dt
            
            # v8.13: 硬约束 - 强制保持在道路范围内
            a, b = self._clamp_to_road(a, b, lane_graph, yaw)
            
            waypoints[i] = [a, b, yaw, v]
        
        return waypoints
    
    def _generate_cutin(
        self,
        npc_state: np.ndarray,
        behavior_plan: BehaviorPlan,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        lane_graph: Optional['LaneGraph'],
        horizon: float,
        dt: float
    ) -> np.ndarray:
        """生成别车轨迹 (多项式变道) - HUGSIM坐标系"""
        n_steps = int(horizon / dt)
        waypoints = np.zeros((n_steps, 4))
        
        a, b, yaw, v = npc_state[:4]
        ego_a, ego_b, ego_yaw, ego_v = ego_state[:4]
        
        # v7.0: 使用目标速度，确保CUTIN时速度合理
        target_v = min(behavior_plan.target_speed, self.constraints.max_speed)
        if target_v < self.constraints.min_speed:
            target_v = max(ego_v + 2.0, self.constraints.min_speed)  # CUTIN需要比ego快
        
        # 计算横向偏移 (需要变道的距离)
        # HUGSIM坐标系: a是横向, b是纵向
        da = ego_a - a
        db = ego_b - b
        
        # 在主车参考系下的横向距离
        # HUGSIM中，横向（左）向量是 (-cos(yaw), -sin(yaw))
        # lateral_offset > 0 表示NPC在ego左侧，需要向右变道
        # lateral_offset < 0 表示NPC在ego右侧，需要向左变道
        lateral_offset = -da * np.cos(ego_yaw) - db * np.sin(ego_yaw)
        
        # 变道时间 (根据横向距离调整)
        lane_change_time = min(3.0, max(1.5, abs(lateral_offset) / 2.0))
        lane_change_steps = int(lane_change_time / dt)
        
        # 累积位移用于轨迹计算
        cumulative_disp = 0.0
        current_v = v
        
        for i in range(n_steps):
            t = i * dt
            
            # v7.0: 动态调整速度向目标速度靠近
            if current_v < target_v:
                accel = min(self.constraints.max_accel, (target_v - current_v) / dt)
                current_v = min(target_v, current_v + accel * dt)
            elif current_v > target_v:
                decel = min(self.constraints.max_decel, (current_v - target_v) / dt)
                current_v = max(target_v, current_v - decel * dt)
            
            if i < lane_change_steps:
                # 变道阶段: 五次多项式横向轨迹
                tau = t / lane_change_time
                # 五次多项式: s(τ) = 10τ³ - 15τ⁴ + 6τ⁵
                s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
                
                # 横向位移 (在HUGSIM坐标系中是a方向)
                lateral_disp = lateral_offset * s
                
                # 纵向位移 (使用累积位移)
                cumulative_disp += current_v * dt
                longitudinal_disp = cumulative_disp
                
                # HUGSIM坐标系转换:
                # 纵向沿yaw方向: b增加
                # 横向垂直yaw: a变化
                # 修复: lateral_offset > 0 表示NPC在左侧需要向右移动(减小a)
                # 所以 lateral_disp 应该是负方向贡献
                a_new = a - longitudinal_disp * np.sin(yaw) - lateral_disp * np.cos(yaw)
                b_new = b + longitudinal_disp * np.cos(yaw) - lateral_disp * np.sin(yaw)
                
                # 计算航向 (切线方向) - v8.2: 添加航向率限制
                if i > 0:
                    da_dt = (a_new - waypoints[i-1, 0]) / dt
                    db_dt = (b_new - waypoints[i-1, 1]) / dt
                    target_yaw = np.arctan2(-da_dt, db_dt)  # HUGSIM坐标系
                    
                    # v8.2: 限制航向变化率
                    prev_yaw = waypoints[i-1, 2]
                    yaw_diff = self._normalize_angle(target_yaw - prev_yaw)
                    max_yaw_change = self.constraints.max_steer_rate * dt
                    yaw_diff = np.clip(yaw_diff, -max_yaw_change, max_yaw_change)
                    yaw_new = self._normalize_angle(prev_yaw + yaw_diff)
                else:
                    yaw_new = yaw
                
                # v8.13: 硬约束 - 强制保持在道路范围内
                a_new, b_new = self._clamp_to_road(a_new, b_new, lane_graph, yaw_new)
                waypoints[i] = [a_new, b_new, yaw_new, current_v]
            else:
                # 变道完成后: 直线行驶 (HUGSIM坐标系)
                if i > 0:
                    prev = waypoints[i-1]
                    a_new = prev[0] - current_v * np.sin(prev[2]) * dt
                    b_new = prev[1] + current_v * np.cos(prev[2]) * dt
                    # v8.13: 硬约束 - 强制保持在道路范围内
                    a_new, b_new = self._clamp_to_road(a_new, b_new, lane_graph, prev[2])
                    waypoints[i] = [a_new, b_new, prev[2], current_v]
                else:
                    waypoints[i] = [a, b, yaw, current_v]
        
        return waypoints
    
    def _generate_brake(
        self,
        npc_state: np.ndarray,
        behavior_plan: BehaviorPlan,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        lane_graph: Optional['LaneGraph'],
        horizon: float,
        dt: float
    ) -> np.ndarray:
        """
        生成减速轨迹 - HUGSIM坐标系
        
        BRAKE行为的核心目的是减速阻挡ego，应该：
        1. 始终减速（不管初始速度多少）
        2. 保持最低速度以持续阻挡
        """
        n_steps = int(horizon / dt)
        waypoints = np.zeros((n_steps, 4))
        
        a, b, yaw, v = npc_state[:4]
        ego_v = ego_state[3]
        
        # BRAKE目标: 比ego慢，形成阻挡
        # 目标速度 = max(ego速度-3, 最小速度)
        target_v = max(ego_v - 3.0, self.constraints.min_speed)
        
        # 使用较温和的减速度 (不超过4 m/s²)
        max_brake_decel = 4.0
        
        for i in range(n_steps):
            # BRAKE行为: 始终尝试减速到目标速度
            if v > target_v:
                decel = min(max_brake_decel, (v - target_v) / dt)
                v = max(target_v, v - decel * dt)
            elif v < target_v:
                # 如果初始速度已经很低，保持当前速度或轻微加速到目标
                accel = min(1.0, (target_v - v) / dt)  # 温和加速
                v = min(target_v, v + accel * dt)
            
            # 确保不低于最小速度
            v = max(v, self.constraints.min_speed)
            
            # 更新位置 (HUGSIM坐标系)
            a = a - v * np.sin(yaw) * dt
            b = b + v * np.cos(yaw) * dt
            
            # v8.13: 硬约束 - 强制保持在道路范围内
            a, b = self._clamp_to_road(a, b, lane_graph, yaw)
            
            waypoints[i] = [a, b, yaw, v]
        
        return waypoints
    
    def _generate_squeeze(
        self,
        npc_state: np.ndarray,
        behavior_plan: BehaviorPlan,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        lane_graph: Optional['LaneGraph'],
        horizon: float,
        dt: float
    ) -> np.ndarray:
        """
        生成侧方挤压轨迹 - HUGSIM坐标系
        
        v7.0改进: 更积极地挤压空间，阻止ego变道
        - 保持与ego并行
        - 逐渐向ego靠近，压缩其可用空间
        - 维持安全距离(2m)避免碰撞
        """
        n_steps = int(horizon / dt)
        waypoints = np.zeros((n_steps, 4))
        
        a, b, yaw, v = npc_state[:4]
        ego_a, ego_b, ego_yaw, ego_v = ego_state[:4]
        
        # 目标: 与主车并行，积极靠近
        target_v = ego_v  # 匹配主车速度
        min_squeeze_dist = 2.5  # 最小挤压距离
        
        for i in range(n_steps):
            # v8.2: 使用ego_prediction获取ego预测位置
            if ego_prediction is not None and len(ego_prediction) > 0:
                # v8.12: 使用与轨迹生成相同的dt
                pred_dt = dt
                target_time = i * dt
                pred_idx = int(target_time / pred_dt)
                pred_idx = min(pred_idx, len(ego_prediction) - 1)
                ego_pred = ego_prediction[pred_idx]
                ego_a, ego_b = ego_pred[0], ego_pred[1]
                if len(ego_pred) > 2:
                    ego_yaw = ego_pred[2]
                if len(ego_pred) > 3:
                    ego_v = ego_pred[3]
            else:
                ego_a = ego_a - ego_v * np.sin(ego_yaw) * dt
                ego_b = ego_b + ego_v * np.cos(ego_yaw) * dt
            
            # 计算纵向距离，调整速度使其保持在ego侧方
            da = ego_a - a
            db = ego_b - b
            
            # 纵向距离 (HUGSIM坐标系)
            longitudinal = -da * np.sin(ego_yaw) + db * np.cos(ego_yaw)
            
            # 调整速度以保持并行 (纵向距离接近0)
            if longitudinal > 1.0:  # ego在前，加速
                target_v = ego_v + 2.0
            elif longitudinal < -1.0:  # ego在后，减速
                target_v = max(ego_v - 2.0, self.constraints.min_speed)
            else:  # 并行，匹配速度
                target_v = ego_v
            
            accel = np.clip((target_v - v) / dt, -self.constraints.max_decel, self.constraints.max_accel)
            v = np.clip(v + accel * dt, self.constraints.min_speed, self.constraints.max_speed)
            
            # 积极向主车方向靠近 (HUGSIM坐标系)
            dist = np.sqrt(da**2 + db**2)
            lateral = -da * np.cos(ego_yaw) - db * np.sin(ego_yaw)
            
            # v8.14: 通过航向调整实现挤压，而非直接横向平移（符合车辆运动学）
            current_lateral_dist = abs(lateral)
            
            if current_lateral_dist > min_squeeze_dist:
                # 计算需要靠近的目标航向
                # 目标方向：朝向ego（用于挤压）
                target_yaw = np.arctan2(-da, db)
                yaw_diff = self._normalize_angle(target_yaw - yaw)
                
                # v8.14: 根据横向距离动态调整转向强度
                # 距离越远，转向越积极
                squeeze_intensity = min(0.6, (current_lateral_dist - min_squeeze_dist) / 5.0 + 0.2)
                yaw_change = yaw_diff * squeeze_intensity
                yaw += np.clip(yaw_change, -self.constraints.max_steer_rate * dt,
                              self.constraints.max_steer_rate * dt)
            
            # v8.14: 只使用运动学公式更新位置，不添加额外横向分量
            a = a - v * np.sin(yaw) * dt
            b = b + v * np.cos(yaw) * dt
            
            # v8.13: 硬约束 - 强制保持在道路范围内
            a, b = self._clamp_to_road(a, b, lane_graph, yaw)
            
            waypoints[i] = [a, b, yaw, v]
        
        return waypoints
    
    def _generate_block(
        self,
        npc_state: np.ndarray,
        behavior_plan: BehaviorPlan,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        lane_graph: Optional['LaneGraph'],
        horizon: float,
        dt: float
    ) -> np.ndarray:
        """
        生成阻挡轨迹 (积极跟随主车变道) - HUGSIM坐标系
        
        关键要求: 如果主车换道，NPC也要换道继续阻挡
        """
        n_steps = int(horizon / dt)
        waypoints = np.zeros((n_steps, 4))
        
        a, b, yaw, v = npc_state[:4]
        ego_a, ego_b, ego_yaw, ego_v = ego_state[:4]
        
        # 目标: 保持在主车前方，积极跟随主车的横向移动
        target_v = max(behavior_plan.target_speed, self.constraints.min_speed)
        
        # 检测主车是否在换道 (通过预测轨迹)
        ego_lane_changing = False
        if ego_prediction is not None and len(ego_prediction) > 5:
            # 计算主车预测轨迹的横向变化
            start_a = ego_prediction[0, 0] if len(ego_prediction[0]) > 0 else ego_a
            end_a = ego_prediction[min(10, len(ego_prediction)-1), 0]
            lateral_change = abs(end_a - start_a)
            ego_lane_changing = lateral_change > 1.0  # 横向变化>1m视为换道
        
        for i in range(n_steps):
            # 调整速度 (略低于主车，保持阻挡位置)
            if v > target_v:
                decel = min(2.0, (v - target_v) / dt)
                v = max(target_v, v - decel * dt)
            elif v < target_v:
                accel = min(self.constraints.max_accel, (target_v - v) / dt)
                v = min(target_v, v + accel * dt)
            
            # 确保不低于最小速度
            v = max(v, self.constraints.min_speed)
            
            # 积极跟随主车的横向位置 (HUGSIM中a是横向)
            # v8.0: 修复ego_prediction索引处理，考虑时间步长差异
            if ego_prediction is not None and len(ego_prediction) > 0:
                # v8.12: 使用与轨迹生成相同的dt
                pred_dt = dt
                target_time = i * dt
                pred_idx = int(target_time / pred_dt)
                pred_idx = min(pred_idx, len(ego_prediction) - 1)
                ego_future = ego_prediction[pred_idx]
                target_a = ego_future[0]  # HUGSIM中第一个是a (横向)
            else:
                # 预测主车a位置 (HUGSIM坐标系)
                target_a = ego_a - ego_v * np.sin(ego_yaw) * i * dt
            
            # v8.14: 通过航向调整跟随主车变道，而非直接横向平移（符合车辆运动学）
            a_diff = target_a - a
            if abs(a_diff) > 0.2:  # 更低阈值，更快响应
                # 计算目标航向以实现横向跟随
                # HUGSIM运动学: a = a - v*sin(yaw)*dt
                # 要增加a（向右移动），需要sin(yaw) < 0，即yaw < 0
                # 要减少a（向左移动），需要sin(yaw) > 0，即yaw > 0
                # 因此: a_diff > 0 需要 yaw < 0（向右转），a_diff < 0 需要 yaw > 0（向左转）
                follow_intensity = 0.8 if ego_lane_changing else 0.5
                
                # v8.14修正: 使用负号修正方向
                # a_diff > 0 时生成负的yaw偏移（向右转）
                desired_yaw_offset = np.arctan2(-a_diff * follow_intensity, v * dt * 2)
                target_yaw = yaw + desired_yaw_offset
                
                yaw_diff = self._normalize_angle(target_yaw - yaw)
                max_yaw_change = self.constraints.max_steer_rate * dt
                yaw = yaw + np.clip(yaw_diff, -max_yaw_change, max_yaw_change)
            
            # v8.14: 只使用运动学公式更新位置，不添加额外横向分量
            a = a - v * np.sin(yaw) * dt
            b = b + v * np.cos(yaw) * dt
            
            # v8.13: 硬约束 - 强制保持在道路范围内
            a, b = self._clamp_to_road(a, b, lane_graph, yaw)
            
            waypoints[i] = [a, b, yaw, v]
        
        return waypoints
    
    def _generate_nominal(
        self,
        npc_state: np.ndarray,
        behavior_plan: BehaviorPlan,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        lane_graph: Optional['LaneGraph'],
        horizon: float,
        dt: float
    ) -> np.ndarray:
        """生成正常驾驶轨迹 (IDM) - HUGSIM坐标系"""
        n_steps = int(horizon / dt)
        waypoints = np.zeros((n_steps, 4))
        
        a, b, yaw, v = npc_state[:4]
        target_v = behavior_plan.target_speed
        
        # IDM参数
        desired_gap = 2.0  # 期望车头时距
        min_gap = 2.0      # 最小间距
        
        for i in range(n_steps):
            # 简化的IDM: 趋向目标速度
            if v < target_v:
                accel = min(self.constraints.max_accel * 0.5, (target_v - v) / dt)
            elif v > target_v:
                accel = -min(self.constraints.max_decel * 0.3, (v - target_v) / dt)
            else:
                accel = 0.0
            
            # v8.6: 更新速度（保证最低速度0.5m/s）
            MIN_SPEED = 2.0  # v8.13: 统一最小速度，符合需求11
            v = np.clip(v + accel * dt, MIN_SPEED, self.constraints.max_speed)
            
            # 更新位置 (HUGSIM坐标系)
            a = a - v * np.sin(yaw) * dt
            b = b + v * np.cos(yaw) * dt
            
            # v8.13: 硬约束 - 强制保持在道路范围内
            a, b = self._clamp_to_road(a, b, lane_graph, yaw)
            
            waypoints[i] = [a, b, yaw, v]
        
        return waypoints
    
    def _validate_constraints(self, waypoints: np.ndarray, dt: float) -> bool:
        """验证轨迹是否满足物理约束"""
        if len(waypoints) < 2:
            return True
        
        for i in range(1, len(waypoints)):
            prev = waypoints[i - 1]
            curr = waypoints[i]
            
            # 检查速度约束
            if curr[3] < -0.1 or curr[3] > self.constraints.max_speed + 0.1:
                return False
            
            # 检查加速度约束
            accel = (curr[3] - prev[3]) / dt
            if accel > self.constraints.max_accel + 0.1 or accel < -self.constraints.max_decel - 0.1:
                return False
            
            # 检查位置连续性 (无瞬移)
            dx = curr[0] - prev[0]
            dy = curr[1] - prev[1]
            dist = np.sqrt(dx**2 + dy**2)
            max_dist = self.constraints.max_speed * dt * 1.5  # 允许一定余量
            if dist > max_dist:
                return False
            
            # 检查转向率约束
            yaw_rate = abs(self._normalize_angle(curr[2] - prev[2])) / dt
            if yaw_rate > self.constraints.max_steer_rate * 1.5:  # 允许一定余量
                return False
        
        return True
    
    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """将角度归一化到 [-π, π]"""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def _apply_boundary_constraints(
        self,
        waypoints: np.ndarray,
        ego_state: np.ndarray
    ) -> np.ndarray:
        """
        应用道路边界约束到轨迹
        
        将超出道路边界的轨迹点约束回道路内
        """
        if self._boundary_estimator is None:
            return waypoints
        
        constrained = waypoints.copy()
        
        for i, wp in enumerate(constrained):
            a, b, yaw, v = wp[0], wp[1], wp[2], wp[3]
            
            # 检查是否超出道路边界
            if not self._boundary_estimator.is_within_road(a, b, yaw, margin=1.0):
                # 约束到道路边界内
                a_new, b_new = self._boundary_estimator.constrain_position(a, b, yaw)
                constrained[i, 0] = a_new
                constrained[i, 1] = b_new
        
        return constrained
    
    def _validate_boundary_constraints(self, waypoints: np.ndarray) -> bool:
        """
        验证轨迹是否满足道路边界约束
        
        Returns:
            bool: 轨迹是否在道路边界内
        """
        if self._boundary_estimator is None:
            return True
        
        # 检查每个轨迹点
        violation_count = 0
        for wp in waypoints:
            a, b, yaw = wp[0], wp[1], wp[2]
            if not self._boundary_estimator.is_within_road(a, b, yaw, margin=2.0):
                violation_count += 1
        
        # 允许少量违规 (轨迹可能在转弯时短暂超出)
        max_violations = max(1, len(waypoints) // 4)
        return violation_count <= max_violations
    
    def _apply_lane_graph_constraints_v81(
        self,
        waypoints: np.ndarray,
        lane_graph: 'LaneGraph'
    ) -> np.ndarray:
        """
        v8.13: 使用LaneGraph应用道路边界约束（强制版本）
        
        硬约束：车辆必须始终在道路范围内！
        这不是可以讨价还价的软约束。
        """
        if lane_graph is None or len(lane_graph.nodes) == 0:
            return waypoints
        
        constrained = waypoints.copy()
        
        # 硬约束：最大允许偏离车道中心的距离
        # 车道宽度3.5m，允许偏离半个车道 = 1.75m，加余量 = 2.0m
        MAX_ALLOWED_DEVIATION = 2.0  # 硬边界！
        
        for i, wp in enumerate(constrained):
            local_pos = np.array([wp[0], wp[1]])  # [a, b] 本地坐标
            
            # v8.1: 使用本地坐标查询方法（自动进行坐标转换）
            lane_dist = lane_graph.get_distance_to_lane_local(local_pos)
            
            if lane_dist is not None and lane_dist > MAX_ALLOWED_DEVIATION:
                # v8.13: 强制拉回到道路边界
                # 找最近的车道中心线点（返回本地坐标）
                nearest_point = lane_graph.get_nearest_lane_point_local(local_pos)
                if nearest_point is not None:
                    # 计算调整向量
                    da = nearest_point[0] - wp[0]
                    db = nearest_point[1] - wp[1]
                    adjustment_dist = np.sqrt(da**2 + db**2)
                    
                    if adjustment_dist > 0.1:
                        # v8.13: 将点拉回到距离车道中心MAX_ALLOWED_DEVIATION的位置
                        # 不是完全拉到车道中心，而是拉到边界附近
                        target_dist = max(0, adjustment_dist - MAX_ALLOWED_DEVIATION)
                        if target_dist > 0:
                            scale = target_dist / adjustment_dist
                            constrained[i, 0] = wp[0] + da * scale
                            constrained[i, 1] = wp[1] + db * scale
        
        return constrained
    
    def _validate_lane_graph_constraints_v81(
        self,
        waypoints: np.ndarray,
        lane_graph: 'LaneGraph'
    ) -> bool:
        """
        v8.1: 使用LaneGraph验证轨迹边界约束（正确的坐标转换版本）
        
        Returns:
            bool: 轨迹是否在合理道路范围内
        """
        if lane_graph is None or len(lane_graph.nodes) == 0:
            return True
        
        violation_count = 0
        for wp in waypoints:
            local_pos = np.array([wp[0], wp[1]])  # [a, b] 本地坐标
            
            # v8.13: 使用本地坐标查询方法，阈值与硬约束一致
            lane_dist = lane_graph.get_distance_to_lane_local(local_pos)
            if lane_dist is not None and lane_dist > 2.0:  # 硬约束阈值
                violation_count += 1
        
        # 允许少量违规
        max_violations = max(1, len(waypoints) // 4)
        return violation_count <= max_violations
    
    # 保留旧方法以兼容（但不再使用）
    def _apply_lane_graph_constraints(
        self,
        waypoints: np.ndarray,
        lane_graph: 'LaneGraph'
    ) -> np.ndarray:
        """
        v8.0 遗留方法 - 已废弃，请使用 _apply_lane_graph_constraints_v81
        
        警告：此方法存在坐标系混淆问题，不应使用
        """
        # v8.1: 直接返回原始waypoints，避免坐标混淆
        return waypoints
    
    def _validate_lane_graph_constraints(
        self,
        waypoints: np.ndarray,
        lane_graph: 'LaneGraph'
    ) -> bool:
        """
        v8.0 遗留方法 - 已废弃，请使用 _validate_lane_graph_constraints_v81
        
        警告：重定向到v8.1版本以避免坐标混淆
        """
        # v8.1: 重定向到正确版本
        return self._validate_lane_graph_constraints_v81(waypoints, lane_graph)
    
    def _find_nearest_lane_point(
        self,
        pos: np.ndarray,
        lane_graph: 'LaneGraph'
    ) -> Optional[np.ndarray]:
        """
        v8.0 遗留方法 - 已废弃
        
        警告：此方法使用世界坐标，但pos是本地坐标，存在坐标系混淆
        请使用 lane_graph.get_nearest_lane_point_local() 代替
        """
        # v8.1: 使用正确的本地坐标查询方法
        if hasattr(lane_graph, 'get_nearest_lane_point_local'):
            return lane_graph.get_nearest_lane_point_local(pos)
        return None
    
    def _find_nearest_lane_distance(
        self,
        pos: np.ndarray,
        lane_graph: 'LaneGraph'
    ) -> Optional[float]:
        """
        v8.0 遗留方法 - 已废弃
        
        警告：此方法使用世界坐标，但pos是本地坐标，存在坐标系混淆
        请使用 lane_graph.get_distance_to_lane_local() 代替
        """
        # v8.1: 使用正确的本地坐标查询方法
        if hasattr(lane_graph, 'get_distance_to_lane_local'):
            return lane_graph.get_distance_to_lane_local(pos)
        return None
