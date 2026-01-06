# -*- coding: utf-8 -*-
"""
轨迹安全检查模块 (TrajectorySafety)

职责：检查单条轨迹的安全性
- TTC (Time-To-Collision) 计算
- 主动碰撞检测
- 道路边界检查
- 最小速度维持检查

与 GlobalSafetyShield 的区别：
- GlobalSafetyShield: 全局多车碰撞解决
- TrajectorySafety: 单条轨迹的安全性验证

Requirements: 2.1, 2.2, 3.6, 10.1, 10.2, 10.3, 11.1, 11.2, 11.3
"""

from dataclasses import dataclass
from typing import Optional, List, TYPE_CHECKING
from enum import Enum
import numpy as np

if TYPE_CHECKING:
    from .lane_graph import LaneGraph
    from .trajectory_generator import Trajectory


class ViolationType(Enum):
    """违规类型"""
    NONE = "none"
    ACTIVE_COLLISION = "active_collision"      # 主动碰撞
    ROAD_BOUNDARY = "road_boundary"            # 道路边界
    STOP_BLOCKING = "stop_blocking"            # 停车阻挡
    PHYSICS_VIOLATION = "physics_violation"    # 物理约束违规


@dataclass
class SafetyResult:
    """安全检查结果"""
    is_safe: bool
    violation_type: ViolationType
    violation_details: Optional[str] = None
    ttc: Optional[float] = None                # Time-To-Collision
    min_distance: Optional[float] = None       # 最小距离
    boundary_violation_index: Optional[int] = None  # 边界违规的轨迹点索引


class TrajectorySafety:
    """
    轨迹安全检查器
    
    检查单条轨迹是否满足安全约束：
    1. 无主动碰撞 (TTC > 1.0s when approaching)
    2. 道路边界合规
    3. 最小速度维持 (> 2 m/s)
    """
    
    # 安全参数
    MIN_TTC = 1.0              # 最小TTC (秒)
    MIN_SPEED = 2.0            # 最小速度 (m/s)
    MAX_STOP_DURATION = 2.0    # 最大停车时长 (秒)
    ROAD_MARGIN = 0.5          # 道路边界余量 (m)
    COLLISION_DISTANCE = 2.0   # 碰撞距离阈值 (m)
    
    def __init__(
        self,
        min_ttc: float = 1.0,
        min_speed: float = 2.0,
        road_margin: float = 0.5
    ):
        """
        初始化安全检查器
        
        Args:
            min_ttc: 最小TTC阈值 (秒)
            min_speed: 最小速度阈值 (m/s)
            road_margin: 道路边界余量 (m)
        """
        self.min_ttc = min_ttc
        self.min_speed = min_speed
        self.road_margin = road_margin
    
    def check(
        self,
        trajectory: 'Trajectory',
        ego_prediction: Optional[np.ndarray],
        lane_graph: Optional['LaneGraph'],
        other_npcs: Optional[List[np.ndarray]] = None
    ) -> SafetyResult:
        """
        检查轨迹安全性
        
        Args:
            trajectory: 待检查的轨迹
            ego_prediction: 主车预测轨迹 [T, 4]
            lane_graph: 车道图
            other_npcs: 其他NPC轨迹列表
            
        Returns:
            SafetyResult: 安全检查结果
        """
        if not trajectory.is_valid or len(trajectory.waypoints) < 2:
            return SafetyResult(
                is_safe=False,
                violation_type=ViolationType.PHYSICS_VIOLATION,
                violation_details="Invalid trajectory"
            )
        
        # 1. 检查主动碰撞
        if ego_prediction is not None:
            collision_result = self._check_active_collision(
                trajectory.waypoints, ego_prediction, trajectory.dt
            )
            if not collision_result.is_safe:
                return collision_result
        
        # 2. 检查道路边界
        if lane_graph is not None:
            boundary_result = self._check_road_boundary(
                trajectory.waypoints, lane_graph
            )
            if not boundary_result.is_safe:
                return boundary_result
        
        # 3. 检查最小速度维持
        speed_result = self._check_min_speed(trajectory.waypoints, trajectory.dt)
        if not speed_result.is_safe:
            return speed_result
        
        return SafetyResult(
            is_safe=True,
            violation_type=ViolationType.NONE
        )
    
    def _check_active_collision(
        self,
        waypoints: np.ndarray,
        ego_prediction: np.ndarray,
        dt: float
    ) -> SafetyResult:
        """
        检查主动碰撞
        
        主动碰撞定义：NPC接近主车 (相对速度 > 0) 且 TTC < 1.0s
        
        **Property 5: No Active Collision**
        **Validates: Requirements 3.6, 10.1, 10.2, 10.3**
        """
        min_len = min(len(waypoints), len(ego_prediction))
        min_ttc = float('inf')
        min_distance = float('inf')
        
        for i in range(min_len):
            npc_pos = waypoints[i, :2]
            ego_pos = ego_prediction[i, :2]
            
            # 计算距离
            distance = np.linalg.norm(npc_pos - ego_pos)
            min_distance = min(min_distance, distance)
            
            # 计算相对速度
            if i > 0:
                npc_v = waypoints[i, 3] if len(waypoints[i]) > 3 else 0
                ego_v = ego_prediction[i, 3] if len(ego_prediction[i]) > 3 else 0
                
                # 计算接近速度 (正值表示NPC在接近主车)
                npc_dir = waypoints[i, :2] - waypoints[i-1, :2]
                ego_dir = ego_prediction[i, :2] - ego_prediction[i-1, :2]
                
                # 相对位置向量
                rel_pos = ego_pos - npc_pos
                rel_pos_norm = np.linalg.norm(rel_pos)
                
                if rel_pos_norm > 0.1:
                    # 相对速度在连线方向的投影
                    rel_vel = (npc_dir - ego_dir) / dt
                    approach_speed = np.dot(rel_vel, rel_pos / rel_pos_norm)
                    
                    # 如果NPC在接近主车
                    if approach_speed > 0.1:
                        # 计算TTC
                        ttc = distance / approach_speed
                        min_ttc = min(min_ttc, ttc)
                        
                        # 检查是否违规
                        if ttc < self.min_ttc and distance < self.COLLISION_DISTANCE * 3:
                            return SafetyResult(
                                is_safe=False,
                                violation_type=ViolationType.ACTIVE_COLLISION,
                                violation_details=f"TTC={ttc:.2f}s < {self.min_ttc}s while approaching",
                                ttc=ttc,
                                min_distance=min_distance
                            )
        
        return SafetyResult(
            is_safe=True,
            violation_type=ViolationType.NONE,
            ttc=min_ttc if min_ttc < float('inf') else None,
            min_distance=min_distance
        )
    
    def _check_road_boundary(
        self,
        waypoints: np.ndarray,
        lane_graph: 'LaneGraph'
    ) -> SafetyResult:
        """
        检查道路边界
        
        **Property 3: Road Boundary Compliance**
        **Validates: Requirements 2.1, 2.2, 2.5**
        """
        for i, wp in enumerate(waypoints):
            x, y = wp[0], wp[1]
            
            # 检查是否在道路内
            lane_id = lane_graph.get_lane_id(x, y)
            
            if lane_id is None:
                return SafetyResult(
                    is_safe=False,
                    violation_type=ViolationType.ROAD_BOUNDARY,
                    violation_details=f"Waypoint {i} at ({x:.2f}, {y:.2f}) outside road boundary",
                    boundary_violation_index=i
                )
        
        return SafetyResult(
            is_safe=True,
            violation_type=ViolationType.NONE
        )
    
    def _check_min_speed(
        self,
        waypoints: np.ndarray,
        dt: float
    ) -> SafetyResult:
        """
        检查最小速度维持
        
        **Property 6: Minimum Speed Maintenance**
        **Validates: Requirements 3.7, 11.1, 11.2, 11.3**
        """
        low_speed_duration = 0.0
        
        for i, wp in enumerate(waypoints):
            v = wp[3] if len(wp) > 3 else 0
            
            if v < self.min_speed:
                low_speed_duration += dt
                
                # 检查是否超过最大停车时长
                if low_speed_duration > self.MAX_STOP_DURATION:
                    return SafetyResult(
                        is_safe=False,
                        violation_type=ViolationType.STOP_BLOCKING,
                        violation_details=f"Speed below {self.min_speed}m/s for {low_speed_duration:.1f}s"
                    )
            else:
                low_speed_duration = 0.0
        
        return SafetyResult(
            is_safe=True,
            violation_type=ViolationType.NONE
        )
    
    def compute_ttc(
        self,
        npc_state: np.ndarray,
        ego_state: np.ndarray
    ) -> Optional[float]:
        """
        计算Time-To-Collision (HUGSIM坐标系)
        
        Args:
            npc_state: NPC状态 [a, b, yaw, v]
            ego_state: 主车状态 [a, b, yaw, v]
            
        Returns:
            TTC (秒) 或 None (如果不会碰撞)
        """
        # 相对位置
        rel_pos = ego_state[:2] - npc_state[:2]
        distance = np.linalg.norm(rel_pos)
        
        if distance < 0.1:
            return 0.0  # 已经碰撞
        
        # 相对速度 (HUGSIM坐标系: da/dt = -v*sin(yaw), db/dt = v*cos(yaw))
        npc_vel = npc_state[3] * np.array([-np.sin(npc_state[2]), np.cos(npc_state[2])])
        ego_vel = ego_state[3] * np.array([-np.sin(ego_state[2]), np.cos(ego_state[2])])
        rel_vel = npc_vel - ego_vel
        
        # 接近速度
        approach_speed = np.dot(rel_vel, rel_pos / distance)
        
        if approach_speed <= 0:
            return None  # 不在接近
        
        return distance / approach_speed
    
    def is_approaching(
        self,
        npc_state: np.ndarray,
        ego_state: np.ndarray
    ) -> bool:
        """
        检查NPC是否在接近主车
        
        Args:
            npc_state: NPC状态 [x, y, yaw, v]
            ego_state: 主车状态 [x, y, yaw, v]
            
        Returns:
            bool: 是否在接近
        """
        ttc = self.compute_ttc(npc_state, ego_state)
        return ttc is not None and ttc > 0
