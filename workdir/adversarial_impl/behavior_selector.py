# -*- coding: utf-8 -*-
"""
行为选择模块 (BehaviorSelector)

职责：根据位置分析结果选择合适的对抗行为
- 位置→行为映射
- 行为状态机管理
- 行为序列规划

Requirements: 1.2, 1.3, 1.4, 1.5, 1.6
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING
import numpy as np

from .position_analyzer import RelativePosition, PositionInfo

if TYPE_CHECKING:
    from .lane_graph import LaneGraph
    from .multi_agent_coordinator import NPCRole

# 延迟导入NPCRole以避免循环导入
# multi_agent_coordinator → trajectory_generator → behavior_selector
_NPCRole = None

def _get_npc_role():
    """延迟获取NPCRole枚举，避免循环导入"""
    global _NPCRole
    if _NPCRole is None:
        try:
            from .multi_agent_coordinator import NPCRole
            _NPCRole = NPCRole
        except ImportError:
            pass
    return _NPCRole


class AdversarialBehavior(Enum):
    """对抗行为类型"""
    CHASE = "chase"                    # 加速追赶 (从后方接近)
    FOLLOW_CLOSE = "follow_close"      # 贴近跟随 (保持小距离)
    CUTIN = "cutin"                    # 别车 (变道到主车前方)
    BRAKE = "brake"                    # 前方减速 (逐渐减速)
    SQUEEZE = "squeeze"                # 侧方挤压 (横向施压)
    BLOCK = "block"                    # 持续阻挡 (跟随主车变道)
    NOMINAL = "nominal"                # 正常驾驶 (IDM跟驰)


class BehaviorPhase(Enum):
    """行为阶段"""
    APPROACH = "approach"      # 接近阶段
    ENGAGE = "engage"          # 执行阶段
    FOLLOW = "follow"          # 跟随阶段
    NOMINAL = "nominal"        # 正常阶段


@dataclass
class BehaviorPlan:
    """行为计划"""
    behavior: AdversarialBehavior      # 当前行为
    phase: BehaviorPhase               # 当前阶段
    target_lane: Optional[str]         # 目标车道
    target_speed: float                # 目标速度 (m/s)
    urgency: float                     # 紧迫度 (0-1)
    next_behaviors: List[AdversarialBehavior] = field(default_factory=list)  # 后续行为序列


class BehaviorSelector:
    """
    行为选择器
    
    根据位置分析结果和当前状态选择合适的对抗行为。
    实现行为状态机，管理行为序列转换。
    """
    
    # 行为转换阈值
    CLOSE_DISTANCE = 5.0           # 贴近距离 (m)
    CUTIN_LEAD_DISTANCE = 3.0      # 别车所需领先距离 (m)
    BLOCK_DISTANCE = 10.0          # 阻挡距离 (m)
    LATERAL_THRESHOLD = 1.5        # 横向距离阈值 (m)，用于无HD地图时判断同车道
    
    # 速度参数
    CHASE_SPEED_OFFSET = 5.0       # 追赶时速度增量 (m/s)
    BRAKE_TARGET_SPEED = 5.0       # 减速目标速度 (m/s)
    MIN_BLOCK_SPEED = 2.0          # 最小阻挡速度 (m/s)
    
    def __init__(self):
        """初始化行为选择器"""
        self._current_behavior = AdversarialBehavior.NOMINAL
        self._current_phase = BehaviorPhase.NOMINAL
        self._behavior_start_time = 0.0
        self._last_evaluation_time = 0.0
        
    def select(
        self,
        position_info: PositionInfo,
        npc_state: np.ndarray,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        current_behavior: AdversarialBehavior,
        lane_graph: Optional['LaneGraph'],
        timestamp: float = 0.0,
        assigned_role: Optional['NPCRole'] = None
    ) -> BehaviorPlan:
        """
        选择行为
        
        Args:
            position_info: 位置分析结果
            npc_state: NPC状态 [x, y, yaw, v]
            ego_state: 主车状态 [x, y, yaw, v]
            ego_prediction: 主车预测轨迹 [T, 4]
            current_behavior: 当前行为
            lane_graph: 车道图
            timestamp: 当前时间戳
            
        Returns:
            BehaviorPlan: 行为计划
        """
        # 更新内部状态
        self._current_behavior = current_behavior
        
        # 根据位置和角色选择初始行为序列
        behavior_sequence = self._get_behavior_sequence(position_info.position, assigned_role)
        
        # 确定当前应执行的行为
        behavior, phase = self._determine_current_behavior(
            position_info, npc_state, ego_state, behavior_sequence, timestamp, assigned_role
        )
        
        # 计算目标参数
        target_speed = self._compute_target_speed(behavior, ego_state, position_info)
        urgency = self._compute_urgency(position_info, behavior)
        target_lane = self._determine_target_lane(behavior, position_info, lane_graph)
        
        # 获取后续行为
        next_behaviors = self._get_next_behaviors(behavior, behavior_sequence)
        
        return BehaviorPlan(
            behavior=behavior,
            phase=phase,
            target_lane=target_lane,
            target_speed=target_speed,
            urgency=urgency,
            next_behaviors=next_behaviors
        )
    
    def _get_behavior_sequence(self, position: RelativePosition, assigned_role: Optional['NPCRole'] = None) -> List[AdversarialBehavior]:
        """
        根据位置和角色获取行为序列
        
        角色优先级 (多车协调时):
        - BLOCKER: 优先执行 CUTIN → BRAKE → BLOCK (前方阻挡)
        - SQUEEZER: 优先执行 SQUEEZE (侧方挤压，阻止变道)
        - CHASER: 优先执行 CHASE → FOLLOW_CLOSE (后方施压)
        
        位置→行为映射 (单车或无角色时):
        - BEHIND: CHASE → FOLLOW_CLOSE → CUTIN → BRAKE → BLOCK
        - AHEAD: CUTIN → BRAKE → BLOCK
        - LEFT/RIGHT: CHASE → SQUEEZE → CUTIN → BRAKE → BLOCK
        - FAR: NOMINAL
        """
        # === vNext: 角色优先的行为序列 ===
        NPCRole = _get_npc_role()
        if NPCRole is not None and assigned_role is not None:
            if assigned_role == NPCRole.BLOCKER:
                # BLOCKER: 快速赶到前方阻挡
                return [
                    AdversarialBehavior.CHASE,
                    AdversarialBehavior.CUTIN,
                    AdversarialBehavior.BRAKE,
                    AdversarialBehavior.BLOCK
                ]
            elif assigned_role == NPCRole.SQUEEZER:
                # SQUEEZER: 侧方挤压，阻止ego变道
                return [
                    AdversarialBehavior.CHASE,
                    AdversarialBehavior.SQUEEZE,
                    AdversarialBehavior.FOLLOW_CLOSE
                ]
            elif assigned_role == NPCRole.CHASER:
                # CHASER: 后方追赶施压 → 超车 → 阻挡 (完整序列)
                return [
                    AdversarialBehavior.CHASE,
                    AdversarialBehavior.FOLLOW_CLOSE,
                    AdversarialBehavior.CUTIN,      # 超车变道
                    AdversarialBehavior.BRAKE,       # 前方减速
                    AdversarialBehavior.BLOCK        # 持续阻挡
                ]
            elif assigned_role == NPCRole.NOMINAL:
                return [AdversarialBehavior.NOMINAL]
        
        # 默认: 根据位置选择行为序列
        sequences = {
            RelativePosition.BEHIND: [
                AdversarialBehavior.CHASE,
                AdversarialBehavior.FOLLOW_CLOSE,
                AdversarialBehavior.CUTIN,
                AdversarialBehavior.BRAKE,
                AdversarialBehavior.BLOCK
            ],
            RelativePosition.AHEAD: [
                AdversarialBehavior.CUTIN,  # 变道到主车车道
                AdversarialBehavior.BRAKE,
                AdversarialBehavior.BLOCK
            ],
            RelativePosition.LEFT: [
                AdversarialBehavior.CHASE,
                AdversarialBehavior.SQUEEZE,  # 侧方挤压
                AdversarialBehavior.CUTIN,
                AdversarialBehavior.BRAKE,
                AdversarialBehavior.BLOCK
            ],
            RelativePosition.RIGHT: [
                AdversarialBehavior.CHASE,
                AdversarialBehavior.SQUEEZE,  # 侧方挤压
                AdversarialBehavior.CUTIN,
                AdversarialBehavior.BRAKE,
                AdversarialBehavior.BLOCK
            ],
            RelativePosition.FAR: [
                AdversarialBehavior.NOMINAL
            ]
        }
        return sequences.get(position, [AdversarialBehavior.NOMINAL])
    
    def _determine_current_behavior(
        self,
        position_info: PositionInfo,
        npc_state: np.ndarray,
        ego_state: np.ndarray,
        behavior_sequence: List[AdversarialBehavior],
        timestamp: float,
        assigned_role: Optional['NPCRole'] = None
    ) -> tuple:
        """确定当前应执行的行为和阶段"""
        if not behavior_sequence:
            return AdversarialBehavior.NOMINAL, BehaviorPhase.NOMINAL
        
        pos = position_info.position
        longitudinal = position_info.longitudinal
        lateral = position_info.lateral
        same_lane = position_info.same_lane
        distance = position_info.distance
        
        # FAR: 正常驾驶
        if pos == RelativePosition.FAR:
            return AdversarialBehavior.NOMINAL, BehaviorPhase.NOMINAL
        
        # === vNext: 角色优先的行为选择 ===
        NPCRole = _get_npc_role()
        if NPCRole is not None and assigned_role is not None:
            if assigned_role == NPCRole.BLOCKER:
                # BLOCKER: 快速赶到前方阻挡
                # 修复: 当无HD地图时，用横向距离判断是否同车道 (|lateral| < 1.5m 视为同车道)
                effectively_same_lane = same_lane or abs(lateral) < self.LATERAL_THRESHOLD
                
                # v8.2: 修复前方BLOCKER逻辑 - 如果已在前方，不应该chase
                if longitudinal > 0:  # 已在ego前方
                    if not effectively_same_lane:  # 不同车道，需要变道阻挡
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                    elif longitudinal < self.BLOCK_DISTANCE:  # 较近，减速阻挡
                        return AdversarialBehavior.BRAKE, BehaviorPhase.ENGAGE
                    else:  # 较远，保持阻挡位置
                        return AdversarialBehavior.BLOCK, BehaviorPhase.FOLLOW
                elif distance > 15.0:  # 在后方且距离远，追赶
                    return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
                elif longitudinal < 0:  # 在ego后方，需要超车
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                else:
                    return AdversarialBehavior.BLOCK, BehaviorPhase.FOLLOW
            
            elif assigned_role == NPCRole.SQUEEZER:
                # SQUEEZER: 侧方挤压，阻止ego变道
                if distance > 10.0:  # 还很远，追赶到ego侧方
                    return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
                elif abs(lateral) > 1.5:  # 在侧方，进行挤压
                    return AdversarialBehavior.SQUEEZE, BehaviorPhase.ENGAGE
                else:  # 贴近跟随
                    return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.FOLLOW
            
            elif assigned_role == NPCRole.CHASER:
                # CHASER: 后方追赶 → 贴近 → 超车 → 阻挡 (完整序列)
                # v8.9: 修复初始位置判断 - 如果已在前方应直接阻挡
                npc_v = npc_state[3]
                ego_v = ego_state[3]
                
                # v8.9: 首先检查是否已经在前方
                if longitudinal > 0:  # 已在ego前方
                    effectively_same_lane = same_lane or abs(lateral) < self.LATERAL_THRESHOLD
                    if not effectively_same_lane:
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                    elif longitudinal < self.BLOCK_DISTANCE:
                        return AdversarialBehavior.BRAKE, BehaviorPhase.ENGAGE
                    else:
                        return AdversarialBehavior.BLOCK, BehaviorPhase.FOLLOW
                elif distance > self.CLOSE_DISTANCE * 2:  # 距离>10m，追赶
                    return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
                elif longitudinal < -3.0:  # 在后方3m+，贴近跟随
                    return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
                elif longitudinal < -0.5 and npc_v > ego_v:  # 接近后方且速度更快，准备超车
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                else:  # 已超车或并行
                    return AdversarialBehavior.BRAKE, BehaviorPhase.ENGAGE
            
            elif assigned_role == NPCRole.NOMINAL:
                return AdversarialBehavior.NOMINAL, BehaviorPhase.NOMINAL
        
        # === 默认: 根据位置选择行为 ===
        # BEHIND: 追赶序列
        # 序列: CHASE → FOLLOW_CLOSE → CUTIN(超车变道) → BRAKE → BLOCK
        # v8.0: 优化转换条件，考虑相对速度
        npc_v = npc_state[3]
        ego_v = ego_state[3]
        
        if pos == RelativePosition.BEHIND:
            if abs(longitudinal) > self.CLOSE_DISTANCE:
                return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
            elif abs(longitudinal) > 2.0:
                # 距离2-5m: 贴近跟随施压
                return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
            elif npc_v > ego_v + 1.0:  # v8.0: 只有当NPC速度明显快于ego时才超车
                # 距离<2m 且速度更快: 执行超车变道
                return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
            else:
                # 距离<2m 但速度不够快: 继续贴近跟随加速
                return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
        
        # AHEAD: 阻挡序列
        if pos == RelativePosition.AHEAD:
            # 修复: 当无HD地图时，用横向距离判断是否同车道
            effectively_same_lane = same_lane or abs(lateral) < self.LATERAL_THRESHOLD
            if not effectively_same_lane:
                return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
            elif longitudinal < self.BLOCK_DISTANCE:
                return AdversarialBehavior.BRAKE, BehaviorPhase.ENGAGE
            else:
                return AdversarialBehavior.BLOCK, BehaviorPhase.FOLLOW
        
        # LEFT/RIGHT: 侧方序列
        if pos in (RelativePosition.LEFT, RelativePosition.RIGHT):
            if abs(lateral) > 3.0:  # 距离较远，追赶
                return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
            elif abs(lateral) > 1.5:  # 在侧方，进行挤压施压
                return AdversarialBehavior.SQUEEZE, BehaviorPhase.ENGAGE
            else:  # 很近了，执行别车
                return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
        
        return AdversarialBehavior.NOMINAL, BehaviorPhase.NOMINAL
    
    def _compute_target_speed(
        self,
        behavior: AdversarialBehavior,
        ego_state: np.ndarray,
        position_info: PositionInfo
    ) -> float:
        """计算目标速度"""
        ego_v = ego_state[3]
        
        if behavior == AdversarialBehavior.CHASE:
            # 追赶: 比主车快
            return ego_v + self.CHASE_SPEED_OFFSET
        
        elif behavior == AdversarialBehavior.FOLLOW_CLOSE:
            # 贴近跟随: 匹配主车速度
            return ego_v
        
        elif behavior == AdversarialBehavior.CUTIN:
            # 别车: 稍快于主车
            return ego_v + 2.0
        
        elif behavior == AdversarialBehavior.BRAKE:
            # 减速: 目标低速
            return max(self.BRAKE_TARGET_SPEED, self.MIN_BLOCK_SPEED)
        
        elif behavior == AdversarialBehavior.SQUEEZE:
            # 挤压: 匹配主车速度
            return ego_v
        
        elif behavior == AdversarialBehavior.BLOCK:
            # 阻挡: 略低于主车
            return max(ego_v - 2.0, self.MIN_BLOCK_SPEED)
        
        else:  # NOMINAL
            return ego_v
    
    def _compute_urgency(
        self,
        position_info: PositionInfo,
        behavior: AdversarialBehavior
    ) -> float:
        """计算紧迫度 (0-1)"""
        distance = position_info.distance
        
        # 距离越近，紧迫度越高
        if distance < 10:
            base_urgency = 1.0
        elif distance < 30:
            base_urgency = 0.7
        elif distance < 50:
            base_urgency = 0.5
        else:
            base_urgency = 0.3
        
        # 行为调整
        behavior_multiplier = {
            AdversarialBehavior.CHASE: 0.8,
            AdversarialBehavior.FOLLOW_CLOSE: 1.0,
            AdversarialBehavior.CUTIN: 1.0,
            AdversarialBehavior.BRAKE: 0.9,
            AdversarialBehavior.SQUEEZE: 0.9,
            AdversarialBehavior.BLOCK: 0.7,
            AdversarialBehavior.NOMINAL: 0.3
        }
        
        return min(1.0, base_urgency * behavior_multiplier.get(behavior, 0.5))
    
    def _determine_target_lane(
        self,
        behavior: AdversarialBehavior,
        position_info: PositionInfo,
        lane_graph: Optional['LaneGraph']
    ) -> Optional[str]:
        """确定目标车道"""
        if behavior in (AdversarialBehavior.CUTIN, AdversarialBehavior.BLOCK):
            # 别车/阻挡: 目标是主车车道
            return position_info.ego_lane_id
        elif behavior == AdversarialBehavior.SQUEEZE:
            # 挤压: 保持当前车道
            return position_info.npc_lane_id
        else:
            # 其他: 无特定目标车道
            return None
    
    def _get_next_behaviors(
        self,
        current: AdversarialBehavior,
        sequence: List[AdversarialBehavior]
    ) -> List[AdversarialBehavior]:
        """获取后续行为列表"""
        if current not in sequence:
            return []
        
        idx = sequence.index(current)
        return sequence[idx + 1:]
    
    def should_reevaluate(self, timestamp: float, interval: float = 0.5) -> bool:
        """
        检查是否需要重新评估行为
        
        Args:
            timestamp: 当前时间戳
            interval: 评估间隔 (默认0.5秒)
            
        Returns:
            bool: 是否需要重新评估
        """
        if timestamp - self._last_evaluation_time >= interval:
            self._last_evaluation_time = timestamp
            return True
        return False
    
    def reset(self):
        """重置状态"""
        self._current_behavior = AdversarialBehavior.NOMINAL
        self._current_phase = BehaviorPhase.NOMINAL
        self._behavior_start_time = 0.0
        self._last_evaluation_time = 0.0
