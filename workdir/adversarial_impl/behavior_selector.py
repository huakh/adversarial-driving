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
from .constants import (
    MIN_ADVERSARIAL_SPEED,
    CHASE_SPEED_OFFSET as CONSTANT_CHASE_SPEED_OFFSET,
    BRAKE_TARGET_SPEED as CONSTANT_BRAKE_TARGET_SPEED,
    FORCE_CUTIN_AFTER_CHASE,
    FORCE_CUTIN_AFTER_FOLLOW,
    FORCE_OVERTAKE_THRESHOLD  # v25.0新增：累计对抗时间阈值
)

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
    APPROACH = "approach"              # 接近交互走廊 (任意初始位置先接近ego)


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
    
    # v9.0: 放宽行为转换阈值，让对抗更激进
    CLOSE_DISTANCE = 15.0          # v9.0: 从 5.0 提高到 15.0 (更早触发贴近跟随)
    CUTIN_LEAD_DISTANCE = 8.0      # v9.0: 从 3.0 提高到 8.0 (更早开始别车)
    BLOCK_DISTANCE = 25.0          # v9.0: 从 10.0 提高到 25.0 (更远开始阻挡)
    LATERAL_THRESHOLD = 2.5        # v9.0: 从 1.5 提高到 2.5 (更宽的同车道判断)
    
    # v18.0: 提高追赶激进度
    # v23.0: 使用constants.py中的常量，避免重复定义
    CHASE_SPEED_OFFSET = CONSTANT_CHASE_SPEED_OFFSET  # 使用统一常量
    BRAKE_TARGET_SPEED = CONSTANT_BRAKE_TARGET_SPEED  # 使用统一常量
    MIN_BLOCK_SPEED = MIN_ADVERSARIAL_SPEED  # 使用统一最小速度常量
    
    # v9.0: 新增远距离追赶阈值
    FAR_CHASE_DISTANCE = 50.0      # 远距离时仍然执行追赶而非 NOMINAL
    
    def __init__(self):
        """初始化行为选择器"""
        self._current_behavior = AdversarialBehavior.NOMINAL
        self._current_phase = BehaviorPhase.NOMINAL
        self._behavior_start_time = 0.0
        self._last_evaluation_time = 0.0
        
        # v20.0新增：累计追赶时间追踪和强制超车机制
        # v23.0: 使用constants.py中的统一常量
        self._chase_start_time: Optional[float] = None
        self._force_cutin_after: float = FORCE_CUTIN_AFTER_CHASE  # 使用统一常量
        self._follow_close_start_time: Optional[float] = None
        self._force_cutin_after_follow: float = FORCE_CUTIN_AFTER_FOLLOW  # 使用统一常量
        
        # v25.0新增：累计对抗时间追踪（不因行为切换而重置）
        # 解决问题：之前CHASE↔FOLLOW_CLOSE切换会重置计时，导致强制超车永远不触发
        self._adversarial_start_time: Optional[float] = None  # 开始对抗的时间
        self._total_adversarial_time: float = 0.0  # 累计对抗时间
        self._force_overtake_threshold: float = FORCE_OVERTAKE_THRESHOLD  # 使用统一常量
        self._force_overtake_triggered: bool = False  # 是否已触发强制超车
        self._cutin_locked: bool = False  # v25.0: 超车锁定标志，一旦开始超车不可回退
        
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
            position_info, npc_state, ego_state, behavior_sequence, timestamp, assigned_role, ego_prediction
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
                # BLOCKER: 负责阻挡Ego
                # v17.0: 完整的对抗序列（支持从后方追赶到前方阻挡的完整流程）
                # 根据方案要求prompt.md第(4)点i):
                # 快速加速接近 → 贴近施压 → 别车超车 → 前方急刹 → 持续阻挡
                return [
                    AdversarialBehavior.CHASE,         # 远距离追赶
                    AdversarialBehavior.FOLLOW_CLOSE,  # 贴近跟随施压
                    AdversarialBehavior.CUTIN,         # 超车别车
                    AdversarialBehavior.BRAKE,         # 前方急刹
                    AdversarialBehavior.BLOCK          # 持续阻挡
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
            elif assigned_role == NPCRole.SECONDARY_BLOCKER:
                # v24.0新增: SECONDARY_BLOCKER - 双前方场景的次要阻挡车
                # 根据方案要求prompt.md第(4)点iv)：
                # "同时对主车的驾驶进行妨碍...不可存在并行驾驶"
                # 保持在主BLOCKER后面，但也执行阻挡行为
                return [
                    AdversarialBehavior.BRAKE,       # 减速等待
                    AdversarialBehavior.BLOCK        # 保持阻挡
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
            # v9.0: FAR 位置也执行追赶序列，不要放弃对抗
            RelativePosition.FAR: [
                AdversarialBehavior.CHASE,      # 远距离追赶
                AdversarialBehavior.FOLLOW_CLOSE,
                AdversarialBehavior.CUTIN,
                AdversarialBehavior.BRAKE,
                AdversarialBehavior.BLOCK
            ],
            # v25.0新增: 十字路口侧方场景 - 先转向接近，再追赶超车
            RelativePosition.LATERAL_APPROACH: [
                AdversarialBehavior.APPROACH,     # 转向接近Ego
                AdversarialBehavior.CHASE,        # 加速追赶
                AdversarialBehavior.FOLLOW_CLOSE, # 贴近跟随
                AdversarialBehavior.CUTIN,        # 超车别车
                AdversarialBehavior.BRAKE,        # 前方减速
                AdversarialBehavior.BLOCK         # 持续阻挡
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
        assigned_role: Optional['NPCRole'] = None,
        ego_prediction: Optional[np.ndarray] = None
    ) -> tuple:
        """确定当前应执行的行为和阶段"""
        if not behavior_sequence:
            return AdversarialBehavior.NOMINAL, BehaviorPhase.NOMINAL
        
        pos = position_info.position
        longitudinal = position_info.longitudinal
        lateral = position_info.lateral
        same_lane = position_info.same_lane
        distance = position_info.distance
        
        # v25.1: 强制超车时机检测（传入position_info以便在前方时解锁）
        # 如果追赶时间过长，强制尝试超车（不再无限追赶）
        # 如果NPC已经在Ego前方，会自动解锁并返回False
        force_cutin = self._check_force_cutin(timestamp, position_info)
        if force_cutin:
            return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
        
        # v9.0: FAR 位置也执行追赶，不放弃对抗
        # 只有超过 FAR_CHASE_DISTANCE (50m) 才考虑放弃
        if pos == RelativePosition.FAR:
            if distance < self.FAR_CHASE_DISTANCE:
                # 仍在可追赶范围内，执行追赶
                self._update_chase_time(timestamp, True)
                return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
            else:
                # 真的太远了，正常驾驶但朝向 ego 方向
                return AdversarialBehavior.APPROACH, BehaviorPhase.APPROACH
        
        # === vNext: 角色优先的行为选择 ===
        NPCRole = _get_npc_role()
        if NPCRole is not None and assigned_role is not None:
            if assigned_role == NPCRole.BLOCKER:
                # BLOCKER: 负责阻挡Ego
                # 修复: 当无HD地图时，用横向距离判断是否同车道 (|lateral| < 1.5m 视为同车道)
                effectively_same_lane = same_lane or abs(lateral) < self.LATERAL_THRESHOLD
                
                # v22.0新增: 检测Ego是否正在变道，用于BLOCKER主动跟随
                ego_lane_changing = self._detect_ego_lane_change(ego_state, ego_prediction)
                
                # v17.0: 单NPC完整对抗序列
                # 根据方案要求prompt.md第(4)点:
                # - 后方: 快速加速接近 → 贴近施压 → 别车超车 → 前方急刹 → 持续阻挡
                # - 前方: 换道到Ego车道 → 前方急刹 → 持续阻挡（跟随Ego变道）
                # - 侧方: 快速接近 → 别车 → 超车 → 前方急刹 → 持续阻挡
                
                npc_v = npc_state[3]
                ego_v = ego_state[3]
                
                # ========== 第一阶段：已在Ego前方 - 执行阻挡序列 ==========
                if longitudinal > 0:  # 已在ego前方
                    # v22.0: 如果Ego正在变道，BLOCKER也要变道跟随
                    if ego_lane_changing and effectively_same_lane:
                        # Ego正在变道逃离，BLOCKER需要CUTIN到Ego的新车道
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                    elif not effectively_same_lane:  # 不同车道，需要变道阻挡
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                    elif longitudinal < self.BLOCK_DISTANCE:  # 较近，减速阻挡
                        return AdversarialBehavior.BRAKE, BehaviorPhase.ENGAGE
                    else:  # 较远，保持阻挡位置（v17.0: BLOCK会跟随Ego变道）
                        return AdversarialBehavior.BLOCK, BehaviorPhase.FOLLOW
                
                # ========== 第二阶段：侧方场景 - 别车超车序列 ==========
                # v20.0: 优化侧方追赶逻辑，解决高fallback率和Guard过度介入问题
                # 侧方NPC：快速接近 → 别车 → 超车 → 前方急刹 → 持续阻挡
                # v28.0关键修复：增加yaw偏差检测，解决侧方NPC不转向问题
                elif abs(lateral) > self.LATERAL_THRESHOLD:  # 横向距离较大，在侧方
                    # v28.0核心修复：计算yaw偏差，决定是否需要大角度转向
                    # NPC运动学：前进方向 = (-sin(yaw), cos(yaw))
                    to_ego_a = ego_state[0] - npc_state[0]
                    to_ego_b = ego_state[1] - npc_state[1]
                    target_yaw_lateral = np.arctan2(-to_ego_a, to_ego_b)
                    current_yaw_lateral = npc_state[2]
                    yaw_diff_lateral = abs(self._normalize_angle(target_yaw_lateral - current_yaw_lateral))
                    
                    # v28.0: 如果yaw偏差>45度，强制使用APPROACH进行转向
                    # 这是解决侧方NPC不转向问题的核心！
                    YAW_TURN_THRESHOLD = np.pi / 4  # 45度
                    if yaw_diff_lateral > YAW_TURN_THRESHOLD:
                        self._update_chase_time(timestamp, False)
                        self._update_follow_close_time(timestamp, False)
                        return AdversarialBehavior.APPROACH, BehaviorPhase.APPROACH
                    
                    if distance > 20.0:  # 远距离时优先接近
                        # 使用APPROACH行为，让NPC转向朝Ego
                        self._update_chase_time(timestamp, True)
                        self._update_follow_close_time(timestamp, False)
                        return AdversarialBehavior.APPROACH, BehaviorPhase.APPROACH
                    elif distance > 10.0:  # 距离较远，快速接近
                        self._update_chase_time(timestamp, True)
                        self._update_follow_close_time(timestamp, False)
                        return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
                    elif abs(lateral) > 3.0:  # 在侧方较远，继续接近
                        # v20.0: 进一步放宽超车速度条件
                        if npc_v > ego_v * 1.0:  # v20.0: 从1.02降低到1.0
                            self._update_chase_time(timestamp, False)
                            self._update_follow_close_time(timestamp, False)
                            return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                        else:
                            self._update_chase_time(timestamp, True)
                            self._update_follow_close_time(timestamp, False)
                            return AdversarialBehavior.CHASE, BehaviorPhase.ENGAGE
                    elif abs(lateral) > 2.0:  # 在侧方，准备别车
                        # v20.0: 直接执行别车
                        self._update_chase_time(timestamp, False)
                        self._update_follow_close_time(timestamp, False)
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                    else:  # 横向距离较近，执行别车
                        self._update_chase_time(timestamp, False)
                        self._update_follow_close_time(timestamp, False)
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                
                # ========== 第三阶段：在Ego后方 - 执行追赶→超车序列 ==========
                else:  # longitudinal <= 0 且 lateral 较小，NPC在Ego正后方
                    # v25.0关键改进：
                    # 1. 超车锁定机制：一旦开始超车，不可回退
                    # 2. 放宽超车触发条件：速度接近或距离较近都可触发
                    # 3. 累计对抗时间超过5秒强制超车
                    
                    # v25.0: 如果超车已锁定，继续执行超车
                    if self._cutin_locked:
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                    
                    # v25.0: 计算是否满足超车条件
                    speed_ready = npc_v >= ego_v * 0.95  # 放宽：速度达到Ego的95%即可
                    distance_ready = distance < 15.0  # 放宽：距离<15m就准备超车
                    time_ready = self._total_adversarial_time > 3.0  # 追赶3秒后更积极
                    very_close = distance < 10.0  # 非常接近时强制超车
                    
                    if distance > self.CLOSE_DISTANCE * 1.5:  # 距离 > 22.5m，远距离追赶
                        self._update_chase_time(timestamp, True)
                        self._update_follow_close_time(timestamp, False)
                        return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
                    elif distance > self.CLOSE_DISTANCE * 0.5:  # 距离 7.5-22.5m
                        # v25.0: 多条件触发超车
                        if (speed_ready and time_ready) or (npc_v > ego_v * 1.01):
                            self._cutin_locked = True  # 锁定超车
                            self._update_chase_time(timestamp, False)
                            self._update_follow_close_time(timestamp, False)
                            return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                        self._update_chase_time(timestamp, False)
                        self._update_follow_close_time(timestamp, True)
                        return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
                    elif npc_v >= ego_v * 0.98 or very_close:  # v25.0: 从1.01放宽到0.98
                        # 速度接近或距离很近，执行超车
                        self._cutin_locked = True  # 锁定超车
                        self._update_chase_time(timestamp, False)
                        self._update_follow_close_time(timestamp, False)
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                    else:  # 距离近但速度不够，继续加速贴近
                        # v25.0: 如果已追赶超过4秒，强制超车
                        if self._total_adversarial_time > 4.0:
                            self._cutin_locked = True
                            return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                        self._update_chase_time(timestamp, False)
                        self._update_follow_close_time(timestamp, True)
                        return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
            
            elif assigned_role == NPCRole.SQUEEZER:
                # SQUEEZER: 侧方挤压，阻止ego变道
                # v24.0完整重写: 根据方案要求prompt.md
                # 关键目标：快速追赶到Ego侧方，保持与Ego纵向并行，阻止Ego变道
                
                # v28.0核心修复：增加yaw偏差检测
                # NPC运动学：前进方向 = (-sin(yaw), cos(yaw))
                to_ego_a_sq = ego_state[0] - npc_state[0]
                to_ego_b_sq = ego_state[1] - npc_state[1]
                target_yaw_sq = np.arctan2(-to_ego_a_sq, to_ego_b_sq)
                current_yaw_sq = npc_state[2]
                yaw_diff_sq = abs(self._normalize_angle(target_yaw_sq - current_yaw_sq))
                
                # v28.0: 如果yaw偏差>45度，强制使用APPROACH进行转向
                YAW_TURN_THRESHOLD_SQ = np.pi / 4  # 45度
                if yaw_diff_sq > YAW_TURN_THRESHOLD_SQ:
                    return AdversarialBehavior.APPROACH, BehaviorPhase.APPROACH
                
                # v21.0新增：检测Ego是否正在变道
                ego_lane_changing = self._detect_ego_lane_change(ego_state, ego_prediction)
                
                # v24.0核心改进：分阶段处理
                # 阶段1: 追赶阶段 - 距离远时快速追赶
                # 阶段2: 变道阶段 - 如果在Ego正后方，需要变道到侧方
                # 阶段3: 并行阶段 - 保持与Ego纵向并行的侧方位置
                
                # 侧方判定阈值
                LATERAL_MIN = 2.0   # 最小侧方距离（避免碰撞）
                LATERAL_MAX = 5.0   # 最大侧方距离（保持压力）
                LONGITUDINAL_BEHIND = -5.0  # 并行范围后界
                LONGITUDINAL_AHEAD = 10.0   # 并行范围前界
                
                is_in_lateral_zone = LATERAL_MIN < abs(lateral) < LATERAL_MAX
                is_in_longitudinal_zone = LONGITUDINAL_BEHIND < longitudinal < LONGITUDINAL_AHEAD
                is_parallel = is_in_lateral_zone and is_in_longitudinal_zone
                
                # === 阶段1: 远距离追赶 ===
                if distance > 15.0:
                    return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
                
                # === 阶段2: Ego正在变道，跟随变道保持侧方压力 ===
                if ego_lane_changing:
                    # Ego正在变道，SQUEEZER也追赶到新位置
                    return AdversarialBehavior.CHASE, BehaviorPhase.ENGAGE
                
                # === 阶段3: 需要变道到侧方 ===
                # v24.0关键修复：当在Ego正后方（横向距离小）时，先变道到侧方
                if abs(lateral) < LATERAL_MIN:
                    # 在Ego正后方或太近，需要变道到侧方
                    if longitudinal < -3.0:
                        # 在后方，需要先加速再变道
                        return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
                    else:
                        # 距离合适，执行变道到侧方
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                
                # === 阶段4: 纵向位置调整 ===
                if longitudinal < LONGITUDINAL_BEHIND:
                    # 落后太多，需要加速追赶到并行位置
                    return AdversarialBehavior.CHASE, BehaviorPhase.ENGAGE
                elif longitudinal > LONGITUDINAL_AHEAD:
                    # 领先太多，减速等待Ego
                    return AdversarialBehavior.BRAKE, BehaviorPhase.ENGAGE
                
                # === 阶段5: 并行挤压 ===
                if is_in_lateral_zone:
                    # 在侧方合适位置，执行挤压
                    return AdversarialBehavior.SQUEEZE, BehaviorPhase.ENGAGE
                elif abs(lateral) > LATERAL_MAX:
                    # 太远了，需要接近
                    return AdversarialBehavior.CHASE, BehaviorPhase.ENGAGE
                else:
                    # 太近了，保持跟随
                    return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.FOLLOW
            
            elif assigned_role == NPCRole.CHASER:
                # CHASER: 后方追赶 → 贴近 → 超车 → 阻挡 (完整序列)
                # v18.0: 优化超车条件，更容易完成超车
                npc_v = npc_state[3]
                ego_v = ego_state[3]
                
                # 首先检查是否已经在前方
                if longitudinal > 0:  # 已在ego前方
                    effectively_same_lane = same_lane or abs(lateral) < self.LATERAL_THRESHOLD
                    if not effectively_same_lane:
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                    elif longitudinal < self.BLOCK_DISTANCE:
                        return AdversarialBehavior.BRAKE, BehaviorPhase.ENGAGE
                    else:
                        return AdversarialBehavior.BLOCK, BehaviorPhase.FOLLOW
                elif distance > self.CLOSE_DISTANCE * 2:  # 距离>30m，追赶
                    return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
                elif distance > self.CLOSE_DISTANCE:  # v18.0: 距离15-30m
                    # 如果速度够快就尝试超车
                    if npc_v > ego_v * 1.02:
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                    return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
                elif longitudinal < -3.0:  # 在后方3m+，贴近跟随
                    # v18.0: 速度够快就超车
                    if npc_v > ego_v * 1.02:
                        return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                    return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
                elif longitudinal < -0.5 and npc_v > ego_v * 0.98:  # v18.0: 放宽条件
                    # 接近后方且速度接近，准备超车
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                else:  # 已超车或并行
                    return AdversarialBehavior.BRAKE, BehaviorPhase.ENGAGE
            
            elif assigned_role == NPCRole.SECONDARY_BLOCKER:
                # v24.0新增: SECONDARY_BLOCKER - 双前方场景的次要阻挡车
                # 策略：保持在Ego前方，但保持与主BLOCKER的纵向间距
                # 核心：跟随Ego变道，但不与主BLOCKER并行
                
                # 检测Ego变道
                ego_lane_changing = self._detect_ego_lane_change(ego_state, ego_prediction)
                effectively_same_lane = same_lane or abs(lateral) < self.LATERAL_THRESHOLD
                
                if not effectively_same_lane:
                    # 不在Ego车道，变道到Ego车道
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                elif ego_lane_changing:
                    # Ego正在变道，跟随变道
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                elif longitudinal > self.BLOCK_DISTANCE:
                    # 距离较远，减速等待
                    return AdversarialBehavior.BRAKE, BehaviorPhase.APPROACH
                else:
                    # 距离合适，保持阻挡
                    return AdversarialBehavior.BLOCK, BehaviorPhase.FOLLOW
            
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
            elif abs(longitudinal) > 5.0:
                # v18.0: 距离5-15m: 如果速度够快就超车，否则贴近跟随
                if npc_v > ego_v * 1.02:
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
            elif abs(longitudinal) > 2.0:
                # 距离2-5m: 准备超车或贴近
                if npc_v > ego_v * 1.02:
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
            elif npc_v > ego_v + 0.5:  # v18.0: 从 +1.0 降低到 +0.5 (更容易超车)
                # 距离<2m 且速度更快: 执行超车变道
                return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
            else:
                # v18.0: 距离非常近时强制尝试超车
                if abs(longitudinal) < 3.0:
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                # 距离近但速度不够快: 继续贴近跟随加速
                return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
        
        # v12.0: AHEAD 阻挡序列 - 核心修复
        # 前方NPC的关键任务：减速等待Ego接近，然后阻挡
        if pos == RelativePosition.AHEAD:
            # 修复: 当无HD地图时，用横向距离判断是否同车道
            effectively_same_lane = same_lane or abs(lateral) < self.LATERAL_THRESHOLD
            
            # v12.0: 距离较远时，减速等待Ego接近
            if longitudinal > self.BLOCK_DISTANCE * 1.5:  # 距离>37.5m
                # 不同车道：变道到Ego车道
                if not effectively_same_lane:
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                # 同车道：减速等待
                return AdversarialBehavior.BRAKE, BehaviorPhase.APPROACH
            
            # 距离适中（10-37.5m）
            if not effectively_same_lane:
                return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
            elif longitudinal < self.BLOCK_DISTANCE:  # <25m
                return AdversarialBehavior.BRAKE, BehaviorPhase.ENGAGE
            else:
                return AdversarialBehavior.BLOCK, BehaviorPhase.FOLLOW
        
        # LEFT/RIGHT: 侧方序列
        # v19.0: 优化侧方场景（如十字路口侧方NPC追赶ego）
        # v26.0: 修复目标yaw计算逻辑
        # v27.0: 与LATERAL_APPROACH一致，使用yaw对准阈值确保转向完成
        # 关键改进：
        # 1. yaw偏差大时强制使用APPROACH转向，不是CHASE
        # 2. 只有yaw对准后才允许使用CHASE/CUTIN
        if pos in (RelativePosition.LEFT, RelativePosition.RIGHT):
            # v26.0修复: 正确计算朝向ego的目标yaw
            # NPC运动学约定：前进方向向量 = (-sin(yaw), cos(yaw))
            to_ego_a = ego_state[0] - npc_state[0]
            to_ego_b = ego_state[1] - npc_state[1]
            target_yaw = np.arctan2(-to_ego_a, to_ego_b)
            current_yaw = npc_state[2]
            yaw_diff = abs(self._normalize_angle(target_yaw - current_yaw))
            
            # v27.0: 使用与LATERAL_APPROACH一致的阈值
            YAW_ALIGNED_THRESHOLD = np.pi / 6  # 30度：方向对准阈值
            YAW_NEEDS_TURN_THRESHOLD = np.pi / 4  # 45度：需要转向阈值
            
            # v27.0核心修复: yaw偏差大时强制使用APPROACH
            if yaw_diff > YAW_NEEDS_TURN_THRESHOLD:
                # 需要大角度转向，使用APPROACH（会触发_fallback_chase_ego）
                return AdversarialBehavior.APPROACH, BehaviorPhase.APPROACH
            
            if distance > 25.0:  # 远距离
                if yaw_diff > YAW_ALIGNED_THRESHOLD:
                    # 方向还未对准，使用APPROACH
                    return AdversarialBehavior.APPROACH, BehaviorPhase.APPROACH
                # 方向已对准，使用CHASE追赶
                return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
            elif distance > 15.0:  # 中远距离
                if yaw_diff > YAW_ALIGNED_THRESHOLD:
                    return AdversarialBehavior.APPROACH, BehaviorPhase.APPROACH
                return AdversarialBehavior.CHASE, BehaviorPhase.ENGAGE
            elif abs(lateral) > 4.0:  # 侧方较远
                if yaw_diff > YAW_ALIGNED_THRESHOLD:
                    return AdversarialBehavior.APPROACH, BehaviorPhase.APPROACH
                return AdversarialBehavior.CHASE, BehaviorPhase.ENGAGE
            elif abs(lateral) > 2.5:  # 在侧方，追赶并准备别车
                if npc_v > ego_v * 1.02:
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                return AdversarialBehavior.CHASE, BehaviorPhase.ENGAGE
            elif abs(lateral) > 1.5:  # 在侧方，进行挤压施压或别车
                if npc_v > ego_v:
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                return AdversarialBehavior.SQUEEZE, BehaviorPhase.ENGAGE
            else:  # 很近了，执行别车
                return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
        
        # v25.0新增: LATERAL_APPROACH - 十字路口侧方场景
        # v26.0修复: 正确计算目标yaw
        # v27.0重大修复：确保大角度转向完成后才切换到追赶/超车行为
        # 关键特点：NPC在另一条路上，需要大角度转向后追赶Ego
        # 行为序列：APPROACH(转向) → CHASE(追赶) → CUTIN(超车) → BRAKE → BLOCK
        if pos == RelativePosition.LATERAL_APPROACH:
            # v26.0修复: 计算朝向Ego的目标yaw
            # NPC运动学：前进方向 = (-sin(yaw), cos(yaw))
            # 要朝向Ego，需要：(-sin(yaw), cos(yaw)) ∝ (to_ego_a, to_ego_b)
            # 所以：target_yaw = arctan2(-to_ego_a, to_ego_b)
            to_ego_a = ego_state[0] - npc_state[0]
            to_ego_b = ego_state[1] - npc_state[1]
            target_yaw = np.arctan2(-to_ego_a, to_ego_b)
            current_yaw = npc_state[2]
            yaw_diff = abs(self._normalize_angle(target_yaw - current_yaw))
            
            # #region agent log
            import json
            try:
                with open('/home/huakanghui/code/HUGSIM/.cursor/debug.log', 'a') as f:
                    f.write(json.dumps({"hypothesisId": "A", "location": "behavior_selector.py:LATERAL_APPROACH", "message": "LATERAL_APPROACH处理", "data": {"to_ego_a": float(to_ego_a), "to_ego_b": float(to_ego_b), "target_yaw": float(target_yaw), "current_yaw": float(current_yaw), "yaw_diff_deg": float(np.degrees(yaw_diff)), "distance": float(distance)}, "timestamp": __import__('time').time()}) + '\n')
            except: pass
            # #endregion
            
            # v27.0：核心修复 - yaw偏差大时必须持续APPROACH，不允许切换到其他行为
            # 问题根因：之前yaw_diff>60°时返回APPROACH，但yaw_diff降到<60°就切换到CHASE/CUTIN
            # 而CHASE/CUTIN不执行大角度转向，导致NPC方向一直错误
            # 解决方案：只有当yaw偏差<30°时才允许切换到追赶/超车行为
            
            YAW_ALIGNED_THRESHOLD = np.pi / 6  # 30度：方向对准阈值
            YAW_NEEDS_TURN_THRESHOLD = np.pi / 4  # 45度：需要转向阈值
            
            # v27.0: 如果yaw偏差>45度，强制使用APPROACH进行转向
            # 这是解决侧方NPC不转向问题的核心
            if yaw_diff > YAW_NEEDS_TURN_THRESHOLD:
                # 必须转向！使用APPROACH行为，它会触发_fallback_chase_ego进行渐进转向
                self._update_chase_time(timestamp, False)
                self._update_follow_close_time(timestamp, False)
                return AdversarialBehavior.APPROACH, BehaviorPhase.APPROACH
            
            # v27.0: 如果已经对准但超车已锁定，继续执行超车
            if self._cutin_locked and yaw_diff < YAW_ALIGNED_THRESHOLD:
                return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
            
            # v27.0: yaw偏差30-45度时，根据距离选择APPROACH或CHASE
            if yaw_diff > YAW_ALIGNED_THRESHOLD:
                # 方向还未完全对准，继续使用APPROACH
                return AdversarialBehavior.APPROACH, BehaviorPhase.APPROACH
            
            # v27.0: yaw偏差<30度，方向已对准，可以根据距离选择行为
            if distance > 20.0:  # 距离较远，加速追赶
                return AdversarialBehavior.CHASE, BehaviorPhase.APPROACH
            elif distance > 10.0:  # 中距离
                npc_v = npc_state[3]
                ego_v = ego_state[3]
                if npc_v >= ego_v * 0.95 and self._total_adversarial_time > 3.0:
                    self._cutin_locked = True
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                return AdversarialBehavior.CHASE, BehaviorPhase.ENGAGE
            else:  # 距离较近，尝试超车
                npc_v = npc_state[3]
                ego_v = ego_state[3]
                if npc_v >= ego_v * 0.90 or distance < 8.0:
                    self._cutin_locked = True
                    return AdversarialBehavior.CUTIN, BehaviorPhase.ENGAGE
                return AdversarialBehavior.FOLLOW_CLOSE, BehaviorPhase.ENGAGE
        
        return AdversarialBehavior.NOMINAL, BehaviorPhase.NOMINAL
    
    def _compute_target_speed(
        self,
        behavior: AdversarialBehavior,
        ego_state: np.ndarray,
        position_info: PositionInfo
    ) -> float:
        """
        计算目标速度
        
        v15.0: 根本性修复 - 位置优先于行为
        
        核心原则（来自方案要求prompt.md）：
            - 前方NPC: 不管距离多近都必须减速阻挡，始终阻挡ego的前进
            - 后方NPC: 必须始终加速追赶，保持近距离跟随
            - 最终目标: 接近Ego并阻挡其正常驾驶
        
        v15.0关键修复：
            - 位置（前方/后方）优先于行为类型
            - 前方NPC的速度必须始终低于Ego
            - 后方NPC的速度必须始终高于Ego
            - 不管当前是什么行为，都遵循这个原则
        """
        ego_v = max(ego_state[3], 1.0)  # 确保ego速度不为0
        distance = position_info.distance
        longitudinal = position_info.longitudinal
        lateral = position_info.lateral
        abs_lateral = abs(lateral)
        
        # v30.7核心修复: 正确判断位置优先级
        # 优先级：纵向位置 > 横向位置
        # 1. 先判断是否明确在前方/后方（纵向位置优先）
        # 2. 只有纵向位置不明确时（[-3,3]区间），才考虑侧方
        # 这避免了已超车的NPC被错误判定为"侧方超车"的问题
        
        is_ahead = longitudinal > 3.0  # NPC在Ego前方（优先判断）
        is_behind = longitudinal < -3.0  # NPC在Ego后方（优先判断）
        # 侧方：纵向位置不明确（[-3,3]之间）且横向距离大
        is_lateral = (not is_ahead) and (not is_behind) and (abs_lateral > 2.5)
        
        # 距离因子：距离越远，调整越激进
        distance_factor = min(3.0, 1.0 + distance / 15.0)
        
        # ===== v30.6修复: 侧方NPC优先处理（超车场景）=====
        # 必须先检查侧方，因为侧方超车时需要保持高速
        if is_lateral:
            # v30.6: 侧方超车/并行时必须保持高速
            if behavior in (AdversarialBehavior.CUTIN, AdversarialBehavior.CHASE, AdversarialBehavior.FOLLOW_CLOSE):
                # 超车中：保持绝对高速完成超车
                min_overtake_speed = 25.0  # 超车最低速度
                overtake_speed = max(ego_v + 15.0, min_overtake_speed)
                return min(overtake_speed, 40.0)
            elif behavior == AdversarialBehavior.SQUEEZE:
                # 侧方挤压：保持与Ego并行
                return ego_v
            elif behavior == AdversarialBehavior.APPROACH:
                # 接近中：适中高速
                return min(max(ego_v + 10.0, 20.0), 35.0)
            else:
                # 其他行为：保持高速
                return max(ego_v + 10.0, 20.0)
        
        # ===== v20.0: 前方NPC始终减速 - 实时严格跟随Ego速度变化 =====
        elif is_ahead:
            # v20.0 核心改进: 前方NPC必须实时锁定Ego速度并保持更慢
            # 关键：不管Ego如何变速，NPC都严格保持比Ego慢
            
            # v20.0: 使用更激进的减速策略
            # 距离因子：距离越远，减速比例越大（让Ego更快追上）
            if distance > 40:
                # 很远距离：大幅减速到Ego的15-20%
                speed_ratio = 0.18
            elif distance > 25:
                # 远距离：减速到Ego的20-30%
                speed_ratio = 0.25
            elif distance > 15:
                # 中距离：减速到Ego的30-40%
                speed_ratio = 0.35
            elif distance > 8:
                # 近距离：减速到Ego的40-50%
                speed_ratio = 0.45
            else:
                # 非常近：保持阻挡速度（Ego的45-55%）
                speed_ratio = 0.50
            
            # v20.0: 目标速度实时跟随Ego
            target = max(ego_v * speed_ratio, self.MIN_BLOCK_SPEED)
            
            # v20.0关键：速度上限更严格，限制为Ego的55%（确保始终明显比Ego慢）
            max_allowed = max(ego_v * 0.55, self.MIN_BLOCK_SPEED)
            return min(target, max_allowed)
        
        # ===== v20.0: 后方NPC始终加速追赶 - 增强追赶激进度 =====
        elif is_behind:
            # 后方NPC必须始终比Ego快！快速接近并超车
            # v20.0: 增强追赶速度，解决无法达到超车条件的问题
            # v29.0核心修复: 进一步提高追赶速度，解决追不上Ego的问题
            # v30.5核心修复: 超车时必须保持绝对高速，不能因为Ego低速而降速
            
            # 距离越远，加速越多
            if distance > 30:
                # 远距离：大幅加速追赶
                target = ego_v + self.CHASE_SPEED_OFFSET * distance_factor * 2.5  # v29.0: 从2.0提高到2.5
            elif distance > 15:
                # 中距离：快速追赶
                target = ego_v + self.CHASE_SPEED_OFFSET * distance_factor * 2.0  # v29.0: 从1.5提高到2.0
            elif distance > 5:
                # 近距离：保持快速追赶，准备超车
                target = ego_v + self.CHASE_SPEED_OFFSET * 1.5  # v29.0: 从1.2提高到1.5
            else:
                # v30.5修复：非常近时（distance<5）正在执行超车
                # 此时必须保持绝对高速完成超车，不能因为Ego低速而降速
                # 超车速度 = max(Ego速度+15, 25) 保证足够的速度差完成超车
                target = max(ego_v + 15.0, 25.0)
            
            # v30.5: 确保超车速度足够高
            # 最小速度差从5提高到10，确保能快速完成超车
            min_speed = max(ego_v + 10.0, 20.0)  # 至少比Ego快10m/s，或最低20m/s
            return max(min(target, 45.0), min_speed)
        
        # ===== v30.7: 其他情况（边界/过渡状态）=====
        else:
            # 这个分支处理：
            # - longitudinal在[-3, 3]之间但lateral<2.5（不是明显侧方）
            # - 各种过渡状态
            
            # v30.7关键修复：区分前方近距离和后方近距离
            # 当NPC在Ego正前方近距离（0 < longitudinal < 3），仍然是阻挡场景
            # 当NPC在Ego正后方近距离（-3 < longitudinal < 0），仍然是追赶场景
            if longitudinal > 0:
                # NPC在Ego前方近距离（0 < longitudinal < 3）
                # 必须遵守前方NPC速度约束：≤ Ego × 0.7
                if behavior in (AdversarialBehavior.BRAKE, AdversarialBehavior.BLOCK):
                    # 阻挡行为：严格减速
                    return max(ego_v * 0.5, self.MIN_BLOCK_SPEED)
                elif behavior == AdversarialBehavior.CUTIN:
                    # 变道阻挡：适中速度完成变道
                    return max(ego_v * 0.6, self.MIN_BLOCK_SPEED)
                else:
                    # 其他行为：不超过Ego速度
                    return max(ego_v * 0.55, self.MIN_BLOCK_SPEED)
            else:
                # NPC在Ego后方近距离（-3 < longitudinal <= 0）
                # 这是超车的最后阶段，需要保持高速完成超车
                if behavior in (AdversarialBehavior.CUTIN, AdversarialBehavior.CHASE, AdversarialBehavior.FOLLOW_CLOSE):
                    # 追赶/超车行为：保持高速完成超车
                    return max(ego_v + 15.0, 25.0)
                elif behavior == AdversarialBehavior.SQUEEZE:
                    return ego_v
                elif behavior == AdversarialBehavior.APPROACH:
                    return min(max(ego_v + 8.0, 15.0), 25.0)
                else:
                    # 后方近距离默认也要保持快速
                    return max(ego_v + 5.0, 15.0)
    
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
            AdversarialBehavior.APPROACH: 0.7,  # v25.1: 添加APPROACH行为（十字路口侧方场景）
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
        # v25.0新增：重置累计对抗时间追踪
        self._adversarial_start_time = None
        self._total_adversarial_time = 0.0
        self._force_overtake_triggered = False
        self._cutin_locked = False
        self._chase_start_time = None
        self._follow_close_start_time = None
    
    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """
        v19.0新增：归一化角度到 [-π, π]
        用于侧方场景的转向角度计算
        """
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def _check_force_cutin(self, timestamp: float, position_info=None) -> bool:
        """
        v25.1重写：检查是否应该强制超车
        v29.0关键修复：后方远距离NPC不应该执行CUTIN，而应继续CHASE
        
        v25.1关键改进：
        - 使用累计对抗时间而非单一行为时间
        - CHASE↔FOLLOW_CLOSE切换不再重置计时
        - 当NPC已在Ego前方时，自动解锁并返回False（切换到BRAKE/BLOCK）
        - 只有完成超车或重置后才清除计时
        
        v29.0关键修复：
        - 如果NPC还在Ego后方较远（>5m），不执行CUTIN，继续CHASE
        - CUTIN只在NPC接近Ego侧方或前方时才有意义
        - 这解决了"后方NPC过早执行CUTIN导致速度下降"的问题
        """
        # #region agent log
        import json
        log_data = {"timestamp_arg": timestamp, "cutin_locked": self._cutin_locked, "force_overtake_triggered": self._force_overtake_triggered, "total_adversarial_time": self._total_adversarial_time, "threshold": self._force_overtake_threshold}
        if position_info is not None:
            log_data["longitudinal"] = float(position_info.longitudinal)
            log_data["lateral"] = float(position_info.lateral)
        try:
            with open('/home/huakanghui/code/HUGSIM/.cursor/debug.log', 'a') as f:
                f.write(json.dumps({"hypothesisId": "B", "location": "behavior_selector.py:_check_force_cutin:entry", "message": "强制超车检测入口", "data": log_data, "timestamp": __import__('time').time()}) + '\n')
        except: pass
        # #endregion
        
        # v25.1关键修复：如果NPC已经在Ego前方且横向距离较近（完成超车），
        # 解锁超车状态，让NPC切换到BRAKE/BLOCK行为
        # v25.1改进：增加横向距离判断，避免十字路口场景误判
        if position_info is not None and position_info.longitudinal > 0:
            # 检查是否真正完成超车（在Ego车道上或接近Ego车道）
            # 只有横向距离<5m时才认为超车成功，否则NPC可能还在另一条路上
            is_in_ego_lane = abs(position_info.lateral) < 5.0
            
            if is_in_ego_lane and (self._cutin_locked or self._force_overtake_triggered):
                # NPC真正完成超车：在Ego前方且在Ego车道上
                # 重置超车锁定状态
                self._cutin_locked = False
                self._force_overtake_triggered = False
                # 重置计时（准备下一轮对抗）
                self._adversarial_start_time = None
                self._total_adversarial_time = 0.0
                # #region agent log
                try:
                    with open('/home/huakanghui/code/HUGSIM/.cursor/debug.log', 'a') as f:
                        f.write(json.dumps({"hypothesisId": "B", "location": "behavior_selector.py:_check_force_cutin:unlocked", "message": "超车完成解锁", "data": {"is_in_ego_lane": is_in_ego_lane}, "timestamp": __import__('time').time()}) + '\n')
                except: pass
                # #endregion
                return False  # 不再强制超车，让行为选择器选择BRAKE/BLOCK
            elif is_in_ego_lane:
                # 在Ego前方且在Ego车道，不需要强制超车
                return False
        
        # v29.0关键修复：如果NPC还在Ego后方较远，不执行CUTIN！
        # CUTIN要求NPC在Ego侧方或前方，在后方时应该继续CHASE
        if position_info is not None and position_info.longitudinal < -5.0:
            # NPC在Ego后方超过5米，不应该执行CUTIN
            # 即使force_overtake_triggered为True，也继续返回False让NPC继续CHASE
            # #region agent log
            try:
                with open('/home/huakanghui/code/HUGSIM/.cursor/debug.log', 'a') as f:
                    f.write(json.dumps({"hypothesisId": "B", "location": "behavior_selector.py:_check_force_cutin:behind_continue_chase", "message": "后方NPC继续CHASE（不执行CUTIN）", "data": {"longitudinal": float(position_info.longitudinal)}, "timestamp": __import__('time').time()}) + '\n')
            except: pass
            # #endregion
            return False  # v29.0: 后方NPC不执行CUTIN，继续CHASE
        
        # v25.0: 如果已经触发过强制超车或超车已锁定，继续执行超车
        # v29.0: 只有在NPC接近Ego侧方时才执行
        if self._force_overtake_triggered or self._cutin_locked:
            return True
        
        # v25.0: 初始化对抗开始时间
        if self._adversarial_start_time is None:
            self._adversarial_start_time = timestamp
        
        # v25.0: 计算累计对抗时间
        self._total_adversarial_time = timestamp - self._adversarial_start_time
        
        # v25.0: 累计对抗时间超过阈值，强制触发超车
        if self._total_adversarial_time > self._force_overtake_threshold:
            self._force_overtake_triggered = True
            # #region agent log
            try:
                with open('/home/huakanghui/code/HUGSIM/.cursor/debug.log', 'a') as f:
                    f.write(json.dumps({"hypothesisId": "B", "location": "behavior_selector.py:_check_force_cutin:force_triggered", "message": "强制超车触发", "data": {"total_time": self._total_adversarial_time, "threshold": self._force_overtake_threshold}, "timestamp": __import__('time').time()}) + '\n')
            except: pass
            # #endregion
            return True
        
        # 保留原有的单行为计时检查（作为备用）
        if self._chase_start_time is not None:
            chase_duration = timestamp - self._chase_start_time
            if chase_duration > self._force_cutin_after:
                self._force_overtake_triggered = True
                return True
        
        if self._follow_close_start_time is not None:
            follow_duration = timestamp - self._follow_close_start_time
            if follow_duration > self._force_cutin_after_follow:
                self._force_overtake_triggered = True
                return True
        
        return False
    
    def _update_chase_time(self, timestamp: float, is_chasing: bool):
        """
        v20.0新增：更新追赶时间追踪
        """
        if is_chasing:
            if self._chase_start_time is None:
                self._chase_start_time = timestamp
        else:
            self._chase_start_time = None
    
    def _update_follow_close_time(self, timestamp: float, is_following: bool):
        """
        v20.0新增：更新贴近跟随时间追踪
        """
        if is_following:
            if self._follow_close_start_time is None:
                self._follow_close_start_time = timestamp
        else:
            self._follow_close_start_time = None
    
    def _detect_ego_lane_change(
        self,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray]
    ) -> bool:
        """
        v21.0新增：检测Ego是否正在变道
        
        当Ego变道时，SQUEEZER应该跟随移动以保持侧方压力
        这满足方案要求"如果主车换道也要继续换道进行对主车的对抗行为"
        
        Args:
            ego_state: Ego当前状态 [a, b, yaw, v]
            ego_prediction: Ego未来轨迹预测
            
        Returns:
            bool: True表示Ego正在变道
        """
        if ego_prediction is None or len(ego_prediction) < 5:
            return False
        
        # 计算Ego的横向移动
        ego_yaw = ego_state[2]
        
        # Ego前进方向
        ego_forward = np.array([np.sin(ego_yaw), np.cos(ego_yaw)])
        # Ego右侧方向
        ego_right = np.array([np.cos(ego_yaw), -np.sin(ego_yaw)])
        
        # 计算未来位移
        future_idx = min(len(ego_prediction) - 1, 15)  # 1.5秒后
        displacement = ego_prediction[future_idx, :2] - ego_prediction[0, :2]
        
        # 横向位移分量
        lateral_disp = abs(np.dot(displacement, ego_right))
        # 纵向位移分量  
        longitudinal_disp = abs(np.dot(displacement, ego_forward))
        
        # 如果横向位移超过阈值且比例较大，认为正在变道
        if lateral_disp > 1.5 and longitudinal_disp > 0:
            lateral_ratio = lateral_disp / max(longitudinal_disp, 0.1)
            if lateral_ratio > 0.15:  # 横向位移占比超过15%
                return True
        
        return False
