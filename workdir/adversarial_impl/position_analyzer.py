# -*- coding: utf-8 -*-
"""
位置分析模块 (PositionAnalyzer)

职责：计算NPC相对于主车的位置关系
- 坐标变换到主车参考系
- 位置分类 (BEHIND, AHEAD, LEFT, RIGHT, FAR)
- 同车道检测

Requirements: 1.1
"""

from enum import Enum
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from .lane_graph import LaneGraph


class RelativePosition(Enum):
    """NPC相对于主车的位置分类"""
    BEHIND = "behind"      # 纵向距离 < -5m (在主车后方)
    AHEAD = "ahead"        # 纵向距离 > 5m (在主车前方)
    LEFT = "left"          # |纵向| <= 5m, 横向 > 1.5m (在主车左侧)
    RIGHT = "right"        # |纵向| <= 5m, 横向 < -1.5m (在主车右侧)
    FAR = "far"            # 距离 > 80m (距离过远)


@dataclass
class PositionInfo:
    """位置分析结果"""
    position: RelativePosition      # 位置分类
    longitudinal: float             # 纵向距离 (+ = 前方, - = 后方)
    lateral: float                  # 横向距离 (+ = 左侧, - = 右侧)
    distance: float                 # 欧氏距离
    same_lane: bool                 # 是否在同一车道
    ego_lane_id: Optional[str]      # 主车当前车道ID
    npc_lane_id: Optional[str]      # NPC当前车道ID
    relative_yaw: float             # 相对航向角 (rad)
    relative_speed: float           # 相对速度 (m/s, + = NPC更快)


class PositionAnalyzer:
    """
    位置分析器
    
    计算NPC相对于主车的位置关系，用于行为选择决策。
    所有计算在主车参考系下进行。
    """
    
    # 位置分类阈值
    LONGITUDINAL_THRESHOLD = 5.0    # 纵向阈值 (m)
    LATERAL_THRESHOLD = 1.5         # 横向阈值 (m)
    FAR_DISTANCE_THRESHOLD = 80.0   # 远距离阈值 (m)
    
    def __init__(self):
        """初始化位置分析器"""
        pass
    
    def analyze(
        self,
        npc_state: np.ndarray,
        ego_state: np.ndarray,
        lane_graph: Optional['LaneGraph'] = None
    ) -> PositionInfo:
        """
        分析NPC相对于主车的位置
        
        Args:
            npc_state: NPC状态 [x, y, yaw, v]
            ego_state: 主车状态 [x, y, yaw, v]
            lane_graph: 车道图 (可选，用于同车道检测)
            
        Returns:
            PositionInfo: 位置分析结果
        """
        # 提取状态 (HUGSIM坐标系: a, b, yaw, v)
        npc_a, npc_b, npc_yaw, npc_v = npc_state[:4]
        ego_a, ego_b, ego_yaw, ego_v = ego_state[:4]
        
        # 计算相对位置 (HUGSIM坐标系)
        da = npc_a - ego_a
        db = npc_b - ego_b
        
        # 变换到主车参考系
        # HUGSIM坐标系: yaw=0时前进方向是+b, 前进向量是(-sin(yaw), cos(yaw))
        cos_yaw = np.cos(ego_yaw)
        sin_yaw = np.sin(ego_yaw)
        
        # 纵向距离 (沿主车航向, +表示在前方)
        # 前进向量: (-sin(yaw), cos(yaw))
        longitudinal = -da * sin_yaw + db * cos_yaw
        # 横向距离 (垂直于主车航向)
        # 符号约定 (HUGSIM坐标系, +a是左侧):
        # - NPC在ego左侧: da > 0 → lateral < 0 → 分类为 LEFT
        # - NPC在ego右侧: da < 0 → lateral > 0 → 分类为 RIGHT
        lateral = -da * cos_yaw - db * sin_yaw
        
        # 欧氏距离
        distance = np.sqrt(da**2 + db**2)
        
        # 相对航向角
        relative_yaw = self._normalize_angle(npc_yaw - ego_yaw)
        
        # 相对速度
        relative_speed = npc_v - ego_v
        
        # 位置分类
        position = self._classify_position(longitudinal, lateral, distance)
        
        # 同车道检测
        # v8.1: 使用LaneGraph的本地坐标查询方法（内部自动坐标转换）
        same_lane = False
        ego_lane_id = None
        npc_lane_id = None
        
        if lane_graph is not None and hasattr(lane_graph, 'get_lane_id_local'):
            # v8.1: 使用正确的本地坐标查询
            ego_lane_id = lane_graph.get_lane_id_local(ego_a, ego_b)
            npc_lane_id = lane_graph.get_lane_id_local(npc_a, npc_b)
            same_lane = (ego_lane_id is not None and 
                        npc_lane_id is not None and 
                        ego_lane_id == npc_lane_id)
        
        # 备用方案：使用横向距离判断同车道
        if ego_lane_id is None and npc_lane_id is None:
            LANE_WIDTH = 3.5  # 标准车道宽度
            if abs(lateral) < LANE_WIDTH / 2:
                same_lane = True
        
        return PositionInfo(
            position=position,
            longitudinal=longitudinal,
            lateral=lateral,
            distance=distance,
            same_lane=same_lane,
            ego_lane_id=ego_lane_id,
            npc_lane_id=npc_lane_id,
            relative_yaw=relative_yaw,
            relative_speed=relative_speed
        )
    
    def _classify_position(
        self,
        longitudinal: float,
        lateral: float,
        distance: float
    ) -> RelativePosition:
        """
        根据相对位置分类
        
        分类逻辑:
        1. 距离 > 80m → FAR
        2. 纵向 < -5m → BEHIND
        3. 纵向 > 5m → AHEAD
        4. |纵向| <= 5m:
           - 横向 > 1.5m → LEFT
           - 横向 < -1.5m → RIGHT
           - 否则根据纵向判断 AHEAD/BEHIND
        """
        # 远距离
        if distance > self.FAR_DISTANCE_THRESHOLD:
            return RelativePosition.FAR
        
        # 后方
        if longitudinal < -self.LONGITUDINAL_THRESHOLD:
            return RelativePosition.BEHIND
        
        # 前方
        if longitudinal > self.LONGITUDINAL_THRESHOLD:
            return RelativePosition.AHEAD
        
        # 侧方 (|纵向| <= 5m)
        # HUGSIM坐标系: +a是左侧
        # lateral < -1.5 表示NPC在ego左侧 → LEFT
        # lateral > +1.5 表示NPC在ego右侧 → RIGHT
        if lateral < -self.LATERAL_THRESHOLD:
            return RelativePosition.LEFT
        if lateral > self.LATERAL_THRESHOLD:
            return RelativePosition.RIGHT
        
        # 非常接近，根据纵向判断
        if longitudinal >= 0:
            return RelativePosition.AHEAD
        else:
            return RelativePosition.BEHIND
    
    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """将角度归一化到 [-π, π]"""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def get_approach_direction(self, position_info: PositionInfo) -> str:
        """
        获取接近方向建议
        
        Args:
            position_info: 位置分析结果
            
        Returns:
            str: 接近方向 ("chase", "intercept", "wait", "nominal")
        """
        pos = position_info.position
        
        if pos == RelativePosition.FAR:
            return "nominal"  # 太远，正常驾驶
        elif pos == RelativePosition.BEHIND:
            return "chase"    # 后方，追赶
        elif pos == RelativePosition.AHEAD:
            return "wait"     # 前方，等待/减速
        else:  # LEFT or RIGHT
            return "intercept"  # 侧方，拦截
