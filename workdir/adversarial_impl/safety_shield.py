# -*- coding: utf-8 -*-
"""
safety_shield.py - 全局安全护盾模块 (vNext)

提供统一的碰撞检测和安全约束：
- 全局碰撞检查（覆盖所有车辆，不只是对抗车）
- 地图边界检查
- 碰撞模式开关（avoid_all / allow_ego_contact / allow_all）
- 优先级裁决

核心解决痛点(3)：感知硬约束、全局碰撞机制
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum

# 严格运动学执行器，避免直接修改位置
from .kinematic_executor import KinematicExecutor


class CollisionMode(Enum):
    """碰撞模式"""
    AVOID_ALL = "avoid_all"                    # 避免所有碰撞
    ALLOW_EGO_CONTACT = "allow_ego_contact"    # 允许与主车接触（对抗测试用）
    ALLOW_ALL = "allow_all"                    # 允许所有碰撞（极端测试用）


@dataclass
class ShieldAction:
    """护盾动作记录"""
    agent_id: str
    action_type: str          # "emergency_avoid", "slow_down", "boundary_correction" (v8.4: 禁止freeze)
    original_state: np.ndarray
    modified_state: np.ndarray
    reason: str
    timestamp: float = 0.0


@dataclass
class CollisionPair:
    """碰撞对"""
    agent_i: str
    agent_j: str
    distance: float
    collision_type: str  # "imminent", "potential"


class GlobalSafetyShield:
    """
    全局安全护盾
    
    统一处理所有车辆间的碰撞检测和安全约束：
    - O(n²) 两两检测，n 通常 < 10，可接受
    - 基于优先级决定让行方（ENGAGE > APPROACH > FOLLOW）
    - 支持不同碰撞模式
    - 记录护盾动作用于日志
    
    解决痛点(3)：不会与环境/其他车发生不真实碰撞、不会穿模
    """
    
    # v8.13: 紧急避让最低速度 - 符合需求11，禁止停车阻挡
    MIN_SPEED = 2.0  # 紧急避让时的最低速度 (m/s)
    
    def __init__(
        self,
        min_gap: float = 5.0,        # v11.0: 增加到5.0m，减少穿模
        critical_gap: float = 3.5,   # v11.0: 增加到3.5m，更早触发紧急避让
        collision_mode: CollisionMode = CollisionMode.AVOID_ALL,
        vehicle_length: float = 4.5,
        vehicle_width: float = 2.0
    ):
        """
        初始化安全护盾
        
        Args:
            min_gap: 最小安全间距（触发减速）
            critical_gap: 紧急间距（触发冻结）
            collision_mode: 碰撞处理模式
            vehicle_length: 车辆长度（用于碰撞检测）
            vehicle_width: 车辆宽度
        """
        self.min_gap = min_gap
        self.critical_gap = critical_gap
        self.collision_mode = collision_mode
        self.vehicle_length = vehicle_length
        self.vehicle_width = vehicle_width
        
        # v30.3: 打印collision_mode用于调试
        print(f"[SafetyShield] Initialized with collision_mode={collision_mode}, min_gap={min_gap}, critical_gap={critical_gap}")
        
        # 护盾动作记录
        self.actions: List[ShieldAction] = []
        self._current_timestamp = 0.0

        # vNext: 使用运动学执行器避免直接修改位置
        self._executor = KinematicExecutor()
    
    def set_collision_mode(self, mode: CollisionMode):
        """设置碰撞模式"""
        self.collision_mode = mode
    
    def resolve(
        self,
        proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        phases: Dict[str, str],
        ego_id: str = "ego",
        dt: float = 0.2
    ) -> Dict[str, np.ndarray]:
        """
        全局碰撞检查与解决（vNext增强版）
        
        vNext改进：
        - P0-4: 两段式预测（几何 + 2s外推），先减速再freeze
        - P0-5: **Shield永远只改NPC**，ego只作为障碍物
        
        Args:
            proposals: {agent_id: next_state} 各车辆的提议状态 [a, b, yaw, v]
            current_states: {agent_id: current_state} 各车辆当前状态
            phases: {agent_id: phase_string} 各车辆的状态机阶段
            ego_id: 主车 ID
            dt: 时间步长
        
        Returns:
            {agent_id: safe_state} 安全修正后的状态
        """
        self.actions.clear()
        
        agent_ids = list(proposals.keys())
        n = len(agent_ids)
        
        if n < 2:
            return {k: self._ensure_numpy(v) for k, v in proposals.items()}
        
        # 复制提议状态
        safe_proposals = {k: self._ensure_numpy(v).copy() for k, v in proposals.items()}
        
        # === vNext P0-4: 两段式预测 ===
        # 阶段1: 几何碰撞检测（当前帧）
        immediate_pairs = self._detect_collisions(safe_proposals, ego_id)
        
        # 阶段2: 2秒外推碰撞预测
        future_pairs = self._detect_future_collisions(
            safe_proposals, current_states, ego_id, 
            prediction_horizon=2.0, dt=dt
        )
        
        # 合并碰撞对（去重）
        all_pairs = immediate_pairs + [p for p in future_pairs 
                                        if not self._pair_exists(p, immediate_pairs)]
        
        # 解决碰撞
        for pair in all_pairs:
            self._resolve_collision_vnext(
                pair,
                safe_proposals,
                current_states,
                phases,
                ego_id,
                dt
            )
        
        # === vNext P0-5: 确保ego永远不被修改 ===
        if ego_id in proposals:
            safe_proposals[ego_id] = self._ensure_numpy(proposals[ego_id]).copy()
        
        return safe_proposals
    
    def _detect_future_collisions(
        self,
        proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        ego_id: str,
        prediction_horizon: float = 2.0,
        dt: float = 0.2
    ) -> List[CollisionPair]:
        """
        v8.9: 基于轨迹预测的碰撞检测
        
        只有当两车轨迹在同一时刻会交叉时才判定为碰撞
        而不是简单的距离阈值检测
        """
        future_pairs = []
        agent_ids = list(proposals.keys())
        n = len(agent_ids)
        
        # 外推步数
        steps = int(prediction_horizon / dt)
        
        # v8.9: 预测所有车辆的轨迹
        trajectories = {}
        for agent_id in agent_ids:
            prop = proposals[agent_id]
            traj = [self._extrapolate_state(prop, step * dt) for step in range(steps + 1)]
            trajectories[agent_id] = traj
        
        # v11.0: 基于轨迹检测碰撞（同一时刻位置检查）
        # 增大阈值到4.5m，减少NPC-NPC穿模
        # 车辆实际碰撞距离约3-4m（考虑车辆尺寸）
        TRAJECTORY_COLLISION_DIST = 4.5  # v11.0: 从3.5m增加到4.5m
        
        for i in range(n):
            for j in range(i + 1, n):
                id_i, id_j = agent_ids[i], agent_ids[j]
                
                # 碰撞模式检查
                if self.collision_mode == CollisionMode.ALLOW_ALL:
                    continue
                if self.collision_mode == CollisionMode.ALLOW_EGO_CONTACT:
                    if id_i == ego_id or id_j == ego_id:
                        continue
                
                traj_i = trajectories[id_i]
                traj_j = trajectories[id_j]
                
                # v8.9: 检查每个时刻两车是否会在同一位置
                min_dist = float('inf')
                collision_step = -1
                for step in range(len(traj_i)):
                    dist = self._compute_distance(traj_i[step], traj_j[step])
                    if dist < min_dist:
                        min_dist = dist
                        collision_step = step
                
                # 只有轨迹在同一时刻会交叉才算碰撞
                if min_dist < TRAJECTORY_COLLISION_DIST:
                    future_pairs.append(CollisionPair(
                        agent_i=id_i,
                        agent_j=id_j,
                        distance=min_dist,
                        collision_type="potential"
                    ))
        
        return future_pairs
    
    def _extrapolate_state(self, state: np.ndarray, t: float) -> np.ndarray:
        """线性外推状态 (HUGSIM坐标系)"""
        if len(state) < 4:
            return state.copy()
        
        a, b, yaw, v = state[0], state[1], state[2], state[3]
        
        # HUGSIM坐标系线性外推: a -= v*sin(yaw)*t, b += v*cos(yaw)*t
        new_a = a - v * np.sin(yaw) * t
        new_b = b + v * np.cos(yaw) * t
        
        return np.array([new_a, new_b, yaw, v])
    
    def _pair_exists(self, pair: CollisionPair, pairs: List[CollisionPair]) -> bool:
        """检查碰撞对是否已存在"""
        for p in pairs:
            if (p.agent_i == pair.agent_i and p.agent_j == pair.agent_j) or \
               (p.agent_i == pair.agent_j and p.agent_j == pair.agent_i):
                return True
        return False
    
    def _resolve_collision_vnext(
        self,
        pair: CollisionPair,
        safe_proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        phases: Dict[str, str],
        ego_id: str,
        dt: float
    ):
        """
        v8.4: 碰撞解决 - 禁止冻结，只允许减速和横向避让
        
        根据需求文档：
        - 禁止停车封锁 (速度必须 > 2 m/s)
        - 使用轨迹/速度控制避免碰撞
        - 必要时放弃对抗行为，但绝不冻结
        """
        id_i, id_j = pair.agent_i, pair.agent_j
        
        # === ego永不被修改 ===
        if id_i == ego_id:
            loser = id_j
        elif id_j == ego_id:
            loser = id_i
        else:
            # 两个都是NPC，根据优先级决定
            pri_i = self._get_priority(id_i, phases.get(id_i, "follow"), ego_id)
            pri_j = self._get_priority(id_j, phases.get(id_j, "follow"), ego_id)
            
            if pri_i > pri_j:
                loser = id_j
            elif pri_j > pri_i:
                loser = id_i
            else:
                # 同优先级：速度快的让
                v_i = safe_proposals[id_i][3] if len(safe_proposals[id_i]) > 3 else 0
                v_j = safe_proposals[id_j][3] if len(safe_proposals[id_j]) > 3 else 0
                loser = id_i if v_i > v_j else id_j
        
        # v8.4: 执行让行动作 - 禁止冻结！
        if loser in current_states:
            original = safe_proposals[loser].copy()
            winner = id_i if loser == id_j else id_j
            
            if pair.collision_type == "imminent":
                # v8.4: 紧急情况 - 强力减速+横向避让，但不冻结
                safe_proposals[loser] = self._emergency_avoid(
                    safe_proposals[loser],
                    current_states[loser],
                    safe_proposals.get(winner, current_states.get(winner)),
                    dt
                )
                action_type = "emergency_avoid"
            else:
                # 预测碰撞：减速
                safe_proposals[loser] = self._slow_down(
                    safe_proposals[loser],
                    current_states[loser],
                    factor=0.6,  # v8.4: 减速因子从0.5改为0.6，更平滑
                    dt=dt
                )
                action_type = "slow_down"
            
            self.actions.append(ShieldAction(
                agent_id=loser,
                action_type=action_type,
                original_state=original,
                modified_state=safe_proposals[loser],
                reason=f"collision_with_{winner}",
                timestamp=self._current_timestamp
            ))
    
    def resolve_with_boundary(
        self,
        proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        phases: Dict[str, str],
        lane_graph: Any,  # LaneGraph 实例
        ego_id: str = "ego",
        dt: float = 0.2
    ) -> Dict[str, np.ndarray]:
        """
        增强版解决：碰撞检查 + 地图边界检查
        
        Args:
            proposals: 提议状态
            current_states: 当前状态
            phases: 状态机阶段
            lane_graph: LaneGraph 实例
            ego_id: 主车 ID
        
        Returns:
            安全修正后的状态
        """
        # 先做碰撞检查
        safe_proposals = self.resolve(proposals, current_states, phases, ego_id, dt)
        
        # 再做地图边界检查（宽松模式：不冻结，只减速）
        if lane_graph is not None:
            for agent_id, proposal in safe_proposals.items():
                if agent_id == ego_id:
                    continue
                
                is_valid, violation = self._check_map_boundary(proposal, lane_graph)
                if not is_valid and agent_id in current_states:
                    # vNext修复：边界违规时不直接冻结，而是减速50%
                    # 这样车辆仍能移动，只是慢一点
                    original = proposal.copy()
                    current = self._ensure_numpy(current_states[agent_id])
                    
                    # 减速处理而不是冻结
                    corrected = self._slow_down(proposal, current, factor=0.5, dt=dt)
                    safe_proposals[agent_id] = corrected
                    
                    self.actions.append(ShieldAction(
                        agent_id=agent_id,
                        action_type="boundary_slowdown",  # 改为slowdown而非correction
                        original_state=original,
                        modified_state=corrected,
                        reason=violation,
                        timestamp=self._current_timestamp
                    ))
        
        return safe_proposals
    
    def _detect_collisions(
        self, 
        proposals: Dict[str, np.ndarray],
        ego_id: str
    ) -> List[CollisionPair]:
        """
        v8.9: 即时碰撞检测
        
        检测当前帧是否存在碰撞风险
        使用实际碰撞阈值(3.5m)而非过大的安全距离
        """
        pairs = []
        agent_ids = list(proposals.keys())
        n = len(agent_ids)
        
        # v8.17: 即时碰撞检测阈值
        # 修复: 降低阈值以3.0m，避免过度阻止对抗行为
        IMMINENT_COLLISION_DIST = 3.0  # 即时碰撞阈值
        
        for i in range(n):
            for j in range(i + 1, n):
                id_i, id_j = agent_ids[i], agent_ids[j]
                prop_i, prop_j = proposals[id_i], proposals[id_j]
                
                # 计算距离
                dist = self._compute_distance(prop_i, prop_j)
                
                # 根据碰撞模式决定是否检测
                if self.collision_mode == CollisionMode.ALLOW_ALL:
                    continue
                
                if self.collision_mode == CollisionMode.ALLOW_EGO_CONTACT:
                    if id_i == ego_id or id_j == ego_id:
                        continue
                
                # v8.9: 只检测真正的碰撞风险
                if dist < IMMINENT_COLLISION_DIST:
                    pairs.append(CollisionPair(
                        agent_i=id_i,
                        agent_j=id_j,
                        distance=dist,
                        collision_type="imminent"
                    ))
        
        return pairs
    
    def _resolve_collision(
        self,
        pair: CollisionPair,
        safe_proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        phases: Dict[str, str],
        ego_id: str,
        dt: float = 0.2
    ):
        """
        v8.4: 解决单个碰撞对 - 禁止冻结
        """
        id_i, id_j = pair.agent_i, pair.agent_j
        
        # 获取优先级
        pri_i = self._get_priority(id_i, phases.get(id_i, "follow"), ego_id)
        pri_j = self._get_priority(id_j, phases.get(id_j, "follow"), ego_id)
        
        # 决定让行方
        if pri_i > pri_j:
            loser = id_j
        elif pri_j > pri_i:
            loser = id_i
        else:
            # 同优先级：速度快的让
            v_i = safe_proposals[id_i][3] if len(safe_proposals[id_i]) > 3 else 0
            v_j = safe_proposals[id_j][3] if len(safe_proposals[id_j]) > 3 else 0
            loser = id_i if v_i > v_j else id_j
        
        # v8.4: 执行让行动作 - 禁止冻结！
        if loser in current_states:
            original = safe_proposals[loser].copy()
            winner = id_i if loser == id_j else id_j
            
            if pair.collision_type == "imminent":
                # v8.4: 紧急情况 - 强力减速+横向避让，但不冻结
                safe_proposals[loser] = self._emergency_avoid(
                    safe_proposals[loser],
                    current_states[loser],
                    safe_proposals.get(winner, current_states.get(winner)),
                    dt
                )
                action_type = "emergency_avoid"
            else:
                # 潜在：减速
                safe_proposals[loser] = self._slow_down(
                    safe_proposals[loser],
                    current_states[loser],
                    factor=0.6,
                    dt=dt
                )
                action_type = "slow_down"
            
            self.actions.append(ShieldAction(
                agent_id=loser,
                action_type=action_type,
                original_state=original,
                modified_state=safe_proposals[loser],
                reason=f"collision_with_{winner}",
                timestamp=self._current_timestamp
            ))
    
    def _get_priority(self, agent_id: str, phase: str, ego_id: str) -> int:
        """
        获取优先级
        
        优先级从高到低：ego > engage > approach > follow
        """
        if agent_id == ego_id:
            return 100  # ego 最高优先级
        
        priority_map = {
            "engage": 3,
            "approach": 2,
            "follow": 1,
            "nominal": 1
        }
        return priority_map.get(phase.lower(), 0)
    
    def _compute_distance(self, state_i: np.ndarray, state_j: np.ndarray) -> float:
        """计算两车间距"""
        da = state_i[0] - state_j[0]
        db = state_i[1] - state_j[1]
        return float(np.sqrt(da**2 + db**2))
    
    def _slow_down(
        self, 
        proposal: np.ndarray, 
        current: np.ndarray,
        factor: float = 0.6,
        dt: float = 0.2
    ) -> np.ndarray:
        """
        减速处理 - 只调整速度，用运动学重算位置
        
        与旧实现的区别：
        - 不再直接修改位置
        - 使用 KinematicExecutor 按新速度重积分
        """
        result = proposal.copy()
        
        # 只调整速度
        MIN_SPEED = 2.0  # 统一最小速度
        if len(result) > 3:
            new_speed = max(MIN_SPEED, proposal[3] * factor)
            # 通过运动学重算位置，避免闪现
            result = self._executor.recompute_position(
                current_state=current,
                target_v=new_speed,
                target_yaw=proposal[2],
                dt=dt
            )
        return result
    
    def _emergency_avoid(
        self,
        proposal: np.ndarray,
        current: np.ndarray,
        other_state: Optional[np.ndarray],
        dt: float = 0.2,
        lane_graph: Optional[Any] = None
    ) -> np.ndarray:
        """
        v8.13: 紧急避让 - 强力减速 + 远离碰撞物体
        
        关键改进：
        1. 更强的减速因子(0.1)
        2. 主动远离碰撞物体
        3. 确保不会接近到安全距离以内
        """
        # 先减速
        speed_factor = 0.3  # 减速到30%，但不低于MIN_SPEED
        target_v = max(self.MIN_SPEED, proposal[3] * speed_factor) if len(proposal) > 3 else self.MIN_SPEED
        
        target_yaw = proposal[2]
        if other_state is not None and len(current) >= 2:
            # 计算远离方向的航向（指向远离 other_state 的方向）
            da = current[0] - other_state[0]
            db = current[1] - other_state[1]
            dist = np.sqrt(da**2 + db**2) + 1e-6
            target_yaw = np.arctan2(-da, db)  # HUGSIM坐标系下朝向db正方向
        
        # 用运动学重算位置，避免直接改坐标
        result = self._executor.recompute_position(
            current_state=current,
            target_v=target_v,
            target_yaw=target_yaw,
            dt=dt
        )
        return result
    
    def _check_map_boundary(
        self, 
        state: np.ndarray, 
        lane_graph: Any
    ) -> Tuple[bool, str]:
        """
        检查是否驶出道路边界
        
        v8.1: 使用LaneGraph的本地坐标查询方法（内部自动坐标转换）
        
        Args:
            state: [a, b, yaw, v] 车辆状态（本地坐标）
            lane_graph: LaneGraph 实例
        
        Returns:
            (is_valid, violation_type)
        """
        try:
            local_pos = np.array([state[0], state[1]])  # [a, b] 本地坐标
            
            # v8.1: 使用新的本地坐标查询方法
            if hasattr(lane_graph, 'get_distance_to_lane_local'):
                lane_dist = lane_graph.get_distance_to_lane_local(local_pos)
                
                # 如果无法查询距离，默认通过
                if lane_dist is None:
                    return True, "ok"
                
                # v8.13: 硬约束 - 与trajectory_generator和plan_adversarial保持一致
                # 车道宽度3.5m，最大允许偏离2m（半个车道宽度+余量）
                MAX_ALLOWED_DEVIATION = 2.0  # 硬边界！
                
                if lane_dist > MAX_ALLOWED_DEVIATION:
                    return False, "lane_deviation"
                
                return True, "ok"
            else:
                # LaneGraph不支持本地坐标查询，默认通过
                return True, "ok"
            
        except Exception as e:
            # 出错时默认通过（避免误杀）
            return True, "check_error"
    
    def _find_nearest_lane_distance(self, pos: np.ndarray, lane_graph: Any) -> Optional[float]:
        """
        找到最近车道的距离
        
        v8.1: 使用LaneGraph的本地坐标查询方法，避免坐标混淆
        """
        try:
            # v8.1: 使用正确的本地坐标查询方法
            if hasattr(lane_graph, 'get_distance_to_lane_local'):
                return lane_graph.get_distance_to_lane_local(pos)
            return None
        except:
            return None
    
    def get_actions(self) -> List[ShieldAction]:
        """获取本帧的护盾动作"""
        return self.actions.copy()
    
    def clear_actions(self):
        """清空护盾动作"""
        self.actions.clear()
    
    def set_timestamp(self, timestamp: float):
        """设置当前时间戳"""
        self._current_timestamp = timestamp
    
    @staticmethod
    def _ensure_numpy(arr) -> np.ndarray:
        """确保是 numpy 数组"""
        if hasattr(arr, 'numpy'):
            return arr.numpy()
        elif hasattr(arr, 'detach'):
            return arr.detach().cpu().numpy()
        else:
            return np.array(arr)


class InteractionGuard:
    """
    交互保护（针对对抗车与主车的近距离交互）
    
    在 Safety Shield 之上提供更细粒度的保护：
    - 避免真正的碰撞（即使在对抗过程中）
    - 保持最小安全距离
    - 限制接近速度
    
    vNext 重构：
    - 禁止直接修改位置坐标（会导致闪现）
    - 只通过调整速度来控制接近行为
    - 使用 KinematicExecutor 重算位置
    """
    
    def __init__(
        self,
        min_distance: float = 2.0,
        max_approach_speed: float = 5.0,
        ttc_threshold: float = 1.5
    ):
        self.min_distance = min_distance
        self.max_approach_speed = max_approach_speed
        self.ttc_threshold = ttc_threshold
        self._executor = KinematicExecutor()
    
    def guard(
        self,
        agent_state: np.ndarray,
        ego_state: np.ndarray,
        raw_action: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """
        交互保护
        
        vNext 重构：只通过速度调整来避免碰撞，禁止直接修改位置
        
        Args:
            agent_state: 周车当前状态 [a, b, yaw, v]
            ego_state: 主车当前状态 [a, b, yaw, v]
            raw_action: 周车的原始动作（下一状态）[a, b, yaw, v]
            dt: 时间步长
        
        Returns:
            修正后的动作 [a, b, yaw, v]
        """
        result = raw_action.copy()
        
        # 计算当前距离
        dist = np.sqrt(
            (agent_state[0] - ego_state[0])**2 + 
            (agent_state[1] - ego_state[1])**2
        )
        
        # 计算下一帧距离
        next_dist = np.sqrt(
            (raw_action[0] - ego_state[0])**2 + 
            (raw_action[1] - ego_state[1])**2
        )
        
        MIN_SPEED = 2.0  # 最小速度
        
        # 检查是否太近 - vNext: 通过减速而非直接修改位置
        if next_dist < self.min_distance:
            # 计算需要的减速因子
            speed_factor = max(0.3, next_dist / self.min_distance)
            new_speed = max(MIN_SPEED, raw_action[3] * speed_factor)
            
            # 使用运动学重算位置
            result = self._executor.recompute_position(
                current_state=agent_state,
                target_v=new_speed,
                target_yaw=raw_action[2],
                dt=dt
            )
        
        # 检查 TTC - vNext: 通过减速而非直接修改位置
        approach_speed = (dist - next_dist) / dt
        if approach_speed > 0:
            ttc = dist / approach_speed
            if ttc < self.ttc_threshold and dist < 10:
                # 限制接近速度：减速到安全速度
                # 安全速度 = max_approach_speed 对应的单步位移
                target_approach_speed = self.max_approach_speed
                if approach_speed > target_approach_speed:
                    speed_factor = target_approach_speed / max(approach_speed, 0.1)
                    new_speed = max(MIN_SPEED, raw_action[3] * speed_factor)
                    
                    # 使用运动学重算位置
                    result = self._executor.recompute_position(
                        current_state=agent_state,
                        target_v=new_speed,
                        target_yaw=raw_action[2],
                        dt=dt
                    )
        
        return result
