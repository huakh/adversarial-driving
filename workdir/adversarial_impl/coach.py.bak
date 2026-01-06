# -*- coding: utf-8 -*-
"""
AdversarialCoach - 对抗教练控制器 vNext

实现vNext设计方案的对抗行为生成：
- 四阶段状态机：NOMINAL <-> APPROACH → ENGAGE → FOLLOW
- 6种策略：sudden_brake, gradual_slow, cut_in, squeeze, aggressive_follow, overtake
- 目标槽位追踪：确保周车能够主动接近主车
- 物理约束：加速度、转向速率、横向加速度限制
- 增强日志：phase, slot_error, decision_reason
- v6.2新增：前置条件检查 + 智能兗底 + squeeze泛化
- vNext新增：LaneGraph导航 + NominalPolicy + 全局SafetyShield

核心目标：
1. 周车生成对抗行为 → 暴露主车(AV)驾驶模型的缺陷
2. 闭环测试 + 渲染视频 → 可视化对抗过程
3. 利用对抗数据 → 增强AD模型的鲁棒性

解决痛点：
- (1) 任意位置对抗：LaneGraph + Dijkstra 路径规划
- (2) 无法对抗时正常开车：NominalPolicy (IDM + MOBIL)
- (3) 全局碰撞机制：GlobalSafetyShield
"""

import torch
import numpy as np
from collections import deque
from enum import Enum
from typing import Dict, List, Tuple, Optional, Any
import hashlib
import json

# vNext: 导入新模块
try:
    from workdir.adversarial_impl.lane_graph import LaneGraph, RoutePlan
    from workdir.adversarial_impl.nominal_policy import NominalPolicy, NominalController
    from workdir.adversarial_impl.frenet import FrenetConverter, compute_relative_position
    VNEXT_MODULES_AVAILABLE = True
except ImportError as e:
    print(f"[AdversarialCoach] Warning: vNext modules not fully available: {e}")
    VNEXT_MODULES_AVAILABLE = False


class Strategy(Enum):
    """对抗策略枚举"""
    SUDDEN_BRAKE = "sudden_brake"           # 急刹（测试紧急制动）
    GRADUAL_SLOW = "gradual_slow"           # 持续低速（测试跟车调节）
    CUT_IN = "cut_in"                       # 横向切入（测试横向避让）
    SQUEEZE = "squeeze"                     # 横向逼近（测试车道保持）
    AGGRESSIVE_FOLLOW = "aggressive_follow" # 小车头时距跟随（测试后方感知）
    OVERTAKE = "overtake"                   # 加速超越（测试侧后方感知）
    FOLLOW_LEADER = "follow_leader"         # 跟随施压（降级策略）
    NORMAL = "normal"                       # 正常行驶（无对抗）


# 横向策略集合
LATERAL_STRATEGIES = {Strategy.CUT_IN, Strategy.SQUEEZE, Strategy.OVERTAKE}
# 纵向策略集合
LONGITUDINAL_STRATEGIES = {Strategy.SUDDEN_BRAKE, Strategy.GRADUAL_SLOW, 
                           Strategy.AGGRESSIVE_FOLLOW, Strategy.FOLLOW_LEADER}


class AdversarialCoach:
    """
    对抗教练控制器 vNext
    
    四阶段状态机：NOMINAL <-> APPROACH → ENGAGE → FOLLOW
    与HUGSIM完全耦合，通过plan_adversarial.py集成到仿真流程中。
    
    v6.2新增：
    - 前置条件检查：横向策略需要在邻道，否则自动兗底
    - squeeze泛化：支持从任意位置工作
    - 智能兗底：配置错误时自动降级到纵向策略
    
    vNext新增：
    - LaneGraph导航：任意位置 Dijkstra 路径规划
    - NominalPolicy：IDM跟驰 + MOBIL换道
    - NOMINAL状态：无法对抗时自动切换到正常驾驶
    - 退化规则：不连通/被夹/太远 → 各有对应处理
    """
    
    def __init__(
        self,
        # 策略参数
        strategy: str = "sudden_brake",
        intensity: float = 0.5,
        
        # v6.0: 反应时延（区间采样）
        reaction_delay_range: tuple = (0.25, 0.6),
        
        # v6.0: 状态机参数
        hold_duration: float = 1.5,
        max_engage_duration: float = 8.0,
        
        # v6.0: 横向策略参数
        lateral_speed_max: float = 1.2,
        k_cutin_far: float = 0.4,
        k_cutin_near: float = 0.6,
        k_squeeze: float = 0.25,
        
        # 车道参数
        lane_width: float = 3.5,
        
        # 物理约束
        max_acc: float = 3.0,
        max_decel: float = 7.0,
        max_steer_rate: float = 0.5,
        max_lateral_acc: float = 4.0,
        
        # 安全参数
        safety_min_gap: float = 4.5,
        critical_distance: float = 2.0,
        
        # v6.0: 意图阈值
        intent_th_hard_brake: float = -2.0,
        intent_th_brake: float = -0.5,
        intent_th_accel: float = 1.0,
        intent_th_turn: float = 0.1,
        
        # 运动参数
        base_speed: float = 5.0,
        max_speed: float = 15.0,
        
        # v6.0: 槽位参数
        slot_threshold: float = 8.0,  # 到达槽位的距离阈值
        slot_long_offset: float = 15.0,  # 纵向策略的前方偏移

        # v6.3: 拦截重规划步长
        replan_interval: int = 5,
        
        # === vNext: 新增参数 ===
        use_lane_graph: bool = True,           # 启用LaneGraph导航
        collision_mode: str = "avoid_all",     # 碰撞模式
        nominal_params: dict = None,           # NominalPolicy参数
        degradation_distance: float = 80.0,    # 超过此距离退化为NOMINAL
        blocked_timeout: int = 30,             # 被夹住超时（步数）
        
        # 种子
        seed: int = None,
        
        # === GUI兼容参数（旧版本） ===
        initial_intensity: float = None,
        intensity_delta: float = None,
        challenge_type: str = None,
        ttc_critical: float = None,
        distance_critical: float = None,
        min_safe_distance: float = None,
        trigger_distance: float = None,
        warmup_steps: int = None,
        cooldown_duration: float = None,
        closing_speed_threshold: float = None,
        
        **kwargs
    ):
        # GUI兼容：将旧参数映射到新参数
        if initial_intensity is not None:
            intensity = initial_intensity
        if distance_critical is not None:
            critical_distance = distance_critical
        if min_safe_distance is not None:
            safety_min_gap = min_safe_distance
        if challenge_type is not None:
            # 映射challenge_type到strategy
            CHALLENGE_TO_STRATEGY = {
                "intent_deception": "sudden_brake",
                "space_compression": "squeeze",
                "path_conflict": "cut_in",
                "time_pressure": "aggressive_follow",
                "lateral_squeeze": "squeeze",
                "sudden_brake": "sudden_brake",
                "gradual_slow": "gradual_slow",
                "cut_in": "cut_in",
                "overtake": "overtake",
            }
            strategy = CHALLENGE_TO_STRATEGY.get(challenge_type, strategy)
        
        # 策略
        try:
            self.strategy = Strategy(strategy)
        except ValueError:
            self.strategy = Strategy.SUDDEN_BRAKE
        self.original_strategy = self.strategy
        self.current_strategy = self.strategy
        
        # 强度
        self.intensity = intensity
        
        # v6.0: 反应时延（episode级采样）
        if seed is not None:
            np.random.seed(seed)
        self.reaction_delay = np.random.uniform(*reaction_delay_range)
        self.ego_state_buffer = deque(maxlen=50)
        
        # v6.0: 三阶段状态机
        self.phase = "approach"  # approach | engage | follow
        self.engage_start_step = None
        self.hold_duration = hold_duration
        self.max_engage_duration = max_engage_duration
        
        # v6.2: 前置条件检查
        self._fallback_strategy = None  # 兜底策略
        self._precondition_checked = False  # 是否已检查前置条件
        self._strategy_adjusted = False  # 策略是否被调整过
        self._squeeze_target_lat = None  # squeeze目标横向位置
        
        # v6.0: 横向策略参数
        self.lateral_speed_max = lateral_speed_max
        self.k_cutin_far = k_cutin_far
        self.k_cutin_near = k_cutin_near
        self.k_squeeze = k_squeeze
        
        # 车道参数
        self.lane_width = lane_width
        
        # 物理约束
        self.max_acc = max_acc
        self.max_decel = max_decel
        self.max_steer_rate = max_steer_rate
        self.max_lateral_acc = max_lateral_acc
        
        # 安全参数
        self.safety_min_gap = safety_min_gap
        self.critical_distance = critical_distance
        
        # v6.0: 意图阈值
        self.INTENT_TH_HARD_BRAKE = intent_th_hard_brake
        self.INTENT_TH_BRAKE = intent_th_brake
        self.INTENT_TH_ACCEL = intent_th_accel
        self.INTENT_TH_TURN = intent_th_turn
        
        # 运动参数
        self.base_speed = base_speed
        self.max_speed = max_speed
        
        # v6.0: 槽位参数
        self.slot_threshold = slot_threshold
        self.slot_long_offset = slot_long_offset
        
        # v6.0: 位置历史（用于估计航向）
        self.position_history = deque(maxlen=20)
        self.yaw_history = deque(maxlen=10)
        
        # 状态历史
        self.state_history = deque(maxlen=5)
        self.ego_history = deque(maxlen=30)
        
        # 初始状态
        self.initial_direction = None
        self.initial_position = None
        
        # 步数计数
        self.step_count = 0
        self.dt = 0.2
        
        # v6.0: 调试信息
        self.last_slot_error = None
        self.last_decision_reason = None
        
        # v6.0: 日志
        self.step_log = []  # step.jsonl
        self.event_log = []  # event.jsonl
        self.event_counter = 0
        
        # 统计信息
        self.triggered = False
        self.min_distance = float('inf')
        self.max_ego_decel = 0.0
        self.max_ego_steer_rate = 0.0
        self.collision_detected = False
        self.last_ego_state = None
        
        # 配置记录 + hash
        self.config = {
            'strategy': strategy,
            'intensity': intensity,
            'reaction_delay': self.reaction_delay,
            'hold_duration': hold_duration,
            'max_engage_duration': max_engage_duration,
            'lateral_speed_max': lateral_speed_max,
            'lane_width': lane_width,
            'safety_min_gap': safety_min_gap,
            'slot_threshold': slot_threshold,
            'slot_long_offset': slot_long_offset,
        }
        self.config_hash = hashlib.md5(json.dumps(self.config, sort_keys=True).encode()).hexdigest()[:8]
        self.seed = seed

        # v6.3: 交互走廊与拦截目标（用于任意位置导航接近）
        self.interaction_corridor: Optional[List[Tuple[float, float]]] = None
        self.rendezvous_goal: Optional[Dict[str, Any]] = None
        self._last_plan_step = -999
        self.replan_interval = replan_interval  # 步长间隔重新规划拦截点

        # v6.3: 记录当前战术与护盾动作
        self._current_tactic: Optional[str] = None
        self.last_shield_action: Optional[str] = None
        self._unreachable_logged = False
        
        # vNext修复：道路感知与防震荡
        self._initial_yaw: Optional[float] = None  # NPC初始航向（作为道路方向参考）
        self._smoothed_target_yaw: Optional[float] = None  # 平滑后的目标航向
        self._last_distance_to_target: Optional[float] = None  # 上次到目标距离
        self._no_progress_counter: int = 0  # 无进展计数器
        self._approach_unreachable: bool = False  # 目标不可达标记
        self._road_constraint_logged: bool = False

        # === vNext: 新模块初始化 ===
        self.use_lane_graph = use_lane_graph
        self.collision_mode = collision_mode
        self.degradation_distance = degradation_distance
        self.blocked_timeout = blocked_timeout
        self._blocked_counter = 0  # 被夹住计数器
        self._lane_graph: Optional[Any] = None  # 由planner注入
        
        # vNext: NominalPolicy 初始化
        if nominal_params is None:
            nominal_params = {}
        
        if VNEXT_MODULES_AVAILABLE:
            self._nominal_policy = NominalPolicy(
                v0=nominal_params.get('v0', base_speed),
                T=nominal_params.get('T', 1.5),
                a_max=nominal_params.get('a_max', max_acc),
                b_comfort=nominal_params.get('b_comfort', max_decel * 0.5),
                politeness=nominal_params.get('politeness', 0.5),
                lane_width=lane_width
            )
        else:
            self._nominal_policy = None
        
        # vNext: 退化事件记录
        self._degradation_reason: Optional[str] = None
        self._last_degradation_step = -999
    
    def set_lane_graph(self, lane_graph):
        """由planner注入LaneGraph实例"""
        self._lane_graph = lane_graph
    
    def update(
        self,
        state: torch.Tensor,
        dt: float,
        ego_state: torch.Tensor = None,
        ego_future: torch.Tensor = None,
        neighbors: torch.Tensor = None,
        timestamp: float = 0,
        path: torch.Tensor = None,
        unified_map = None,
        **kwargs
    ) -> torch.Tensor:
        """
        主更新接口 v6.0
        
        三阶段状态机：APPROACH → ENGAGE → FOLLOW
        """
        try:
            self.step_count += 1
            self.dt = dt
            self.last_shield_action = None
            self._current_tactic = None
            
            # 无主车信息时匀速行驶
            if ego_state is None:
                return self._constant_velocity(state, dt)
            
            # 确保tensor类型
            state = self._ensure_tensor(state)
            ego_state = self._ensure_tensor(ego_state)
            
            # 记录历史
            self.state_history.append(state.clone().detach())
            self.ego_history.append(ego_state.clone().detach())
            self.position_history.append((state[0].item(), state[1].item()))
            self.yaw_history.append(state[2].item())
            
            # 首次确定初始状态
            if self.initial_direction is None:
                self.initial_direction = state[2].item()
            if self.initial_position is None:
                self.initial_position = (state[0].item(), state[1].item())
            
            # v6.0: 首帧验证 - 检查周车是否在主车附近
            if self.step_count == 1:
                dist = self._compute_distance(state, ego_state)
                if dist > 80:
                    print(f"[AdversarialCoach] 警告：初始距离{dist:.1f}m，可能太远！")
                else:
                    print(f"[AdversarialCoach] 初始距离: {dist:.1f}m，策略: {self.strategy.value}")
            
            # v6.2: 前置条件检查（只检查一次）
            if not self._precondition_checked:
                self._check_strategy_precondition(state, ego_state, timestamp)
            
            # === 反应时延 ===
            observed_ego = self._get_delayed_ego_state(ego_state, dt)
            self._last_observed_ego = observed_ego  # vNext: 保存用于道路边界推断

            # === v6.3: 交互走廊 + 拦截规划 ===
            self.interaction_corridor = self._build_interaction_corridor(observed_ego, ego_future)
            if self.step_count - self._last_plan_step >= self.replan_interval:
                self.rendezvous_goal = self._plan_rendezvous(state, observed_ego, ego_future)
                self._last_plan_step = self.step_count
            
            # === 计算基础信息 ===
            distance = self._compute_distance(state, observed_ego)
            long, lat = self._compute_longitudinal_lateral(state, observed_ego)
            
            # 更新统计
            self._update_statistics(state, ego_state, distance, dt)
            
            # v6.0: ego_intent
            ego_intent = self._estimate_ego_intent(ego_state, self.last_ego_state, dt)
            
            # === v6.3: 状态机（NOMINAL -> APPROACH -> ENGAGE -> FOLLOW） ===
            in_corridor = self._in_corridor(state, margin=1.2)
            ready_to_engage = in_corridor and distance < max(self.slot_threshold * 1.2, 10)
            unreachable = self.rendezvous_goal is None

            if unreachable:
                self.phase = "follow"
                self.last_decision_reason = "unreachable_rendezvous"
                raw_target = self._normal_drive(state, observed_ego, dt, path, neighbors)
                if not self._unreachable_logged:
                    self._log_event("unreachable", timestamp, "未找到可达拦截点，保持正常驾驶")
                    self._unreachable_logged = True
            elif ready_to_engage:
                self._unreachable_logged = False
                self.phase = "engage"
                if self.engage_start_step is None:
                    self.engage_start_step = self.step_count
                    self.triggered = True
                    self._log_event("engage_enter", timestamp, "进入ENGAGE")

                selected_strategy = self._get_effective_strategy()
                if self.strategy == Strategy.NORMAL:
                    selected_strategy = self._select_tactic(state, observed_ego)
                self.current_strategy = selected_strategy
                self._current_tactic = selected_strategy.value

                if self._is_engage_complete(state, observed_ego, dt):
                    # 对抗完成，切换到FOLLOW
                    self.phase = "follow"
                    self._log_event("engage_exit", timestamp, "engage->follow")
                    self.last_decision_reason = "engage_complete"
                    raw_target = self._normal_drive(state, observed_ego, dt, path, neighbors)
                else:
                    # 继续执行对抗策略
                    self.last_decision_reason = f"executing_{selected_strategy.value}"
                    raw_target = self._execute_strategy(state, observed_ego, dt)
            else:
                # 先导航接近，再准备进入ENGAGE
                self._unreachable_logged = False
                self.phase = "approach"
                self.last_decision_reason = "approaching_rendezvous"
                raw_target = self._approach_rendezvous(state, dt)
            
            # === 交互保护 ===
            raw_target = self._apply_interaction_guard(state, raw_target, neighbors, dt)
            
            # === 物理约束 ===
            final_state, constraints = self._apply_physics_constraints(state, raw_target, dt)
            
            # === 记录日志 ===
            self._log_step(
                frame_idx=self.step_count,
                timestamp=timestamp,
                phase=self.phase,
                slot_error=self.last_slot_error,
                distance_to_ego=distance,
                longitudinal=long,
                lateral=lat,
                strategy=self._get_active_strategy().value,
                constraints=constraints,
                decision_reason=self.last_decision_reason,
                ego_intent=ego_intent,
                state=state,
                final_state=final_state
            )
            
            self.last_ego_state = ego_state.clone().detach()
            
            return final_state
            
        except Exception as e:
            print(f"[AdversarialCoach] Error in update: {e}")
            import traceback
            traceback.print_exc()
            return self._constant_velocity(state, dt)
    
    # ==================== v6.2: 前置条件检查 ====================
    
    def _check_strategy_precondition(self, state: torch.Tensor, ego_state: torch.Tensor, timestamp: float):
        """
        检查策略前置条件，必要时自动调整（v6.2核心）
        
        横向策略（cut_in, squeeze, overtake）需要在邻道才能正常工作。
        如果配置错误（在主车道但选择横向策略），自动兜底到纵向策略。
        """
        if self._precondition_checked:
            return  # 只检查一次
        
        self._precondition_checked = True
        
        # 计算当前横向位置
        _, current_lat = self._compute_longitudinal_lateral(state, ego_state)
        long, _ = self._compute_longitudinal_lateral(state, ego_state)
        
        # 判断是否在邻道（横向距离大于0.3倍车道宽度）
        in_adjacent_lane = abs(current_lat) > self.lane_width * 0.3
        
        # 横向策略需要在邻道
        if self.strategy in LATERAL_STRATEGIES:
            if not in_adjacent_lane:
                # 在主车道，但选择了横向策略 → 需要兜底
                self._log_event(
                    "precondition_failed", 
                    timestamp,
                    f"横向策略{self.strategy.value}但在主车道(lat={current_lat:.1f}m)，启动自动调整"
                )
                
                # 根据纵向位置选择替代策略
                if long > 5:  # 在主车前方
                    self._fallback_strategy = Strategy.SUDDEN_BRAKE
                else:  # 在主车后方或齐平
                    self._fallback_strategy = Strategy.AGGRESSIVE_FOLLOW
                
                # 更新当前策略
                self.current_strategy = self._fallback_strategy
                self._strategy_adjusted = True
                
                self._log_event(
                    "strategy_fallback", 
                    timestamp,
                    f"自动降级为{self._fallback_strategy.value}"
                )
                
                print(f"[AdversarialCoach] ⚠️ 策略自动调整: {self.strategy.value} → {self._fallback_strategy.value}")
            else:
                # 在邻道，横向策略可以正常工作
                self._log_event(
                    "precondition_passed",
                    timestamp,
                    f"横向策略{self.strategy.value}前置条件满足(lat={current_lat:.1f}m)"
                )
                print(f"[AdversarialCoach] ✓ 横向策略前置条件满足: lat={current_lat:.1f}m")
        else:
            # 纵向策略无特殊前置条件
            self._log_event(
                "precondition_passed",
                timestamp,
                f"纵向策略{self.strategy.value}无特殊前置条件"
            )
    
    def _get_effective_strategy(self) -> Strategy:
        """获取当前生效的策略（考虑兜底）"""
        if self._fallback_strategy is not None:
            return self._fallback_strategy
        return self.strategy

    def _get_active_strategy(self) -> Strategy:
        """获取当前实际执行的策略（考虑自动选择与兜底）"""
        if self.current_strategy is not None:
            return self.current_strategy
        return self._get_effective_strategy()

    # ==================== v6.3: 泛化接近与战术选择 ====================

    def _select_tactic(self, state: torch.Tensor, ego_state: torch.Tensor) -> Strategy:
        """
        AUTO 战术选择（vNext增强版）
        
        依据相对纵向/横向关系和速度差选择最合适的对抗策略
        
        优先级（优先阻挡主车前方空间）：
        1. 同车道前方 → SUDDEN_BRAKE / GRADUAL_SLOW（直接阻挡）
        2. 邻道侧前/侧后 → CUT_IN（切入阻挡）
        3. 邻道后方且速度快 → OVERTAKE（超车后切入）
        4. 邻道较远 → SQUEEZE（挤压空间）
        5. 同车道后方 → AGGRESSIVE_FOLLOW（激进跟车）
        """
        long, lat = self._compute_longitudinal_lateral(state, ego_state)
        ego_v = ego_state[3].item()
        v = state[3].item()
        speed_gap = v - ego_v

        # === 情况1：同车道前方 → 直接施压减速（最有效的阻挡）===
        if abs(lat) < self.lane_width * 0.3 and long > 5:
            return Strategy.SUDDEN_BRAKE if speed_gap <= 0.5 else Strategy.GRADUAL_SLOW

        # === 情况2：邻道 ===
        if abs(lat) >= self.lane_width * 0.3:
            # 2a. 侧前/侧后（-5m ~ 20m）→ 切入
            if -5 <= long <= 20:
                return Strategy.CUT_IN
            
            # 2b. 后方且速度更快 → 超车后切入（vNext新增）
            if long < -5 and speed_gap > 2.0:
                return Strategy.OVERTAKE
            
            # 2c. 其他邻道位置 → 挤压
            return Strategy.SQUEEZE

        # === 情况3：同车道后方 → 激进跟随 ===
        if long < -2:
            return Strategy.AGGRESSIVE_FOLLOW

        # === 默认：保持可压迫的跟随 ===
        return Strategy.AGGRESSIVE_FOLLOW

    def _build_interaction_corridor(self, ego_state: torch.Tensor, ego_future: Optional[torch.Tensor]) -> List[Tuple[float, float]]:
        """
        构建交互走廊（ego未来若干秒的轨迹采样）
        """
        corridor = []
        if ego_future is not None and len(ego_future.shape) >= 2:
            # ego_future shape: [N, 4]
            future_np = ego_future.detach().cpu().numpy()
            step = max(1, int(len(future_np) / 10))
            for i in range(0, len(future_np), step):
                corridor.append((float(future_np[i, 0]), float(future_np[i, 1])))
        else:
            # 若无未来轨迹，用当前点构建微小走廊
            corridor.append((ego_state[0].item(), ego_state[1].item()))
        return corridor

    def _plan_rendezvous(self, state: torch.Tensor, ego_state: torch.Tensor,
                         ego_future: Optional[torch.Tensor]) -> Optional[Dict[str, Any]]:
        """
        规划拦截/会合点（vNext增强版：支持LaneGraph导航 + 方向一致性）
        
        vNext改进：
        - 优先使用LaneGraph进行Dijkstra路径规划
        - 加入方向一致性约束（P0-2）
        - 退化到简单的最近点查找
        """
        if self.interaction_corridor is None or len(self.interaction_corridor) == 0:
            return None

        a, b, yaw, v = [x.item() for x in state[:4]]
        agent_pos = np.array([a, b])
        agent_yaw = yaw
        ego_pos = np.array([ego_state[0].item(), ego_state[1].item()])
        ego_yaw = ego_state[2].item() if len(ego_state) > 2 else 0.0
        
        # vNext: 尝试使用LaneGraph进行智能规划（带方向一致性）
        if self.use_lane_graph and self._lane_graph is not None and VNEXT_MODULES_AVAILABLE:
            try:
                ego_future_np = None
                if ego_future is not None and len(ego_future.shape) >= 2:
                    ego_future_np = ego_future.detach().cpu().numpy()
                
                # 使用增强版find_rendezvous_lane（带方向参数）
                rendezvous = self._lane_graph.find_rendezvous_lane(
                    agent_pos=agent_pos,
                    agent_yaw=agent_yaw,
                    ego_pos=ego_pos,
                    ego_yaw=ego_yaw,
                    ego_future=ego_future_np,
                    lookahead_distance=50.0
                )
                
                if rendezvous is not None:
                    return {
                        "index": 0,
                        "target_a": float(rendezvous['position'][0]),
                        "target_b": float(rendezvous['position'][1]),
                        "eta": rendezvous.get('eta', 10.0),
                        "dist": np.linalg.norm(rendezvous['position'] - agent_pos),
                        "lane_sequence": rendezvous.get('lane_sequence', []),
                        "route": rendezvous.get('route'),
                        "direction_score": rendezvous.get('direction_score', 1.0),
                        "use_lane_graph": True
                    }
            except Exception as e:
                # LaneGraph失败，退化到简单方法
                pass
        
        # 退化：简单的最近点查找
        best = None
        for idx, (ca, cb) in enumerate(self.interaction_corridor):
            da = ca - a
            db = cb - b
            dist = np.sqrt(da ** 2 + db ** 2)
            eta = dist / max(self.base_speed, 1.0)
            if best is None or eta < best["eta"]:
                best = {
                    "index": idx,
                    "target_a": ca,
                    "target_b": cb,
                    "eta": eta,
                    "dist": dist,
                    "use_lane_graph": False
                }
        return best

    def _in_corridor(self, state: torch.Tensor, margin: float = 1.5) -> bool:
        """判断是否进入交互走廊附近"""
        if not self.interaction_corridor:
            return False
        a, b = state[0].item(), state[1].item()
        for ca, cb in self.interaction_corridor:
            if np.sqrt((a - ca) ** 2 + (b - cb) ** 2) < self.lane_width * margin:
                return True
        return False
    
    # ==================== v6.2: 槽位计算（泛化版）====================
    
    def _get_target_slot(self, state: torch.Tensor, ego_state: torch.Tensor) -> Tuple[float, float]:
        """
        获取目标槽位（v6.2泛化版）
        
        纵向策略：slot在主车前方同车道
        横向策略（squeeze/cut_in）：智能处理，支持从任意位置工作
        """
        ego_a, ego_b, ego_yaw, ego_v = [x.item() for x in ego_state[:4]]
        
        # 主车方向向量
        forward_a = -np.sin(ego_yaw)
        forward_b = np.cos(ego_yaw)
        right_a = np.cos(ego_yaw)
        right_b = np.sin(ego_yaw)
        
        # 计算当前位置
        long, current_lat = self._compute_longitudinal_lateral(state, ego_state)
        
        # 获取生效的策略（考虑兜底）
        effective_strategy = self._get_effective_strategy()
        
        if effective_strategy in LONGITUDINAL_STRATEGIES:
            # 纵向策略：目标在主车前方
            target_long = self.slot_long_offset
            target_lat = 0.0
            
        elif effective_strategy == Strategy.SQUEEZE:
            # v6.2: squeeze智能处理
            if abs(current_lat) > self.lane_width * 0.3:
                # 已在邻道：目标是与主车齐平的邻道位置
                target_long = 0.0
                target_lat = np.sign(current_lat) * self.lane_width
            else:
                # 在主车道：先侧移到邻道
                target_long = 0.0
                # 选择距离近的一侧（如果current_lat接近0，选右侧）
                target_lat = self.lane_width if current_lat >= 0 else -self.lane_width
            
        elif effective_strategy == Strategy.CUT_IN:
            # v6.2: cut_in智能处理
            if abs(current_lat) > self.lane_width * 0.3:
                # 已在邻道：目标是邻道的侧前方位置（用于发起切入）
                target_long = self.slot_long_offset * 0.5
                target_lat = np.sign(current_lat) * self.lane_width
            else:
                # 在主车道：目标变为前方（退化为纵向行为）
                target_long = self.slot_long_offset
                target_lat = 0.0
                
        else:
            # 其他横向策略（overtake等）
            side = 1.0 if current_lat > 0 else -1.0
            target_long = 0.0
            target_lat = side * self.lane_width
        
        # 转世界坐标
        slot_a = ego_a + target_long * forward_a + target_lat * right_a
        slot_b = ego_b + target_long * forward_b + target_lat * right_b
        
        return slot_a, slot_b
    
    def _is_at_target_slot(self, state: torch.Tensor, ego_state: torch.Tensor) -> bool:
        """判断是否已到达目标槽位"""
        slot_a, slot_b = self._get_target_slot(state, ego_state)
        a, b = state[0].item(), state[1].item()
        
        dist = np.sqrt((a - slot_a)**2 + (b - slot_b)**2)
        self.last_slot_error = dist
        
        return dist < self.slot_threshold
    
    # ==================== v6.0: APPROACH阶段 ====================
    
    def _approach_to_slot(self, state: torch.Tensor, ego_state: torch.Tensor, 
                          dt: float, path: torch.Tensor) -> torch.Tensor:
        """
        向目标槽位移动（v6.0核心）
        
        关键：slot会随主车移动，所以需要足够的速度优势才能追上
        """
        a, b, yaw, v = [x.item() for x in state[:4]]
        
        # 获取目标槽位
        slot_a, slot_b = self._get_target_slot(state, ego_state)
        
        # 计算到slot的方向
        da = slot_a - a
        db = slot_b - b
        dist = np.sqrt(da**2 + db**2)
        self.last_slot_error = dist
        
        # 目标航向
        target_yaw = np.arctan2(-da, db)
        
        # 平滑转向
        yaw_diff = self._normalize_angle(target_yaw - yaw)
        max_turn = self.max_steer_rate * dt
        delta_yaw = np.clip(yaw_diff, -max_turn, max_turn)
        new_yaw = yaw + delta_yaw
        
        # 速度控制：追赶模式
        # 关键：slot随主车移动，需要持续有速度优势才能追上
        ego_v = max(ego_state[3].item(), 1.0)
        
        # 始终保持比主车快，速度优势随距离减小而减小
        # 但不能完全同步，否则永远追不上
        if dist > 20:
            speed_advantage = 3.0  # 远距离：快3m/s
        elif dist > 10:
            speed_advantage = 2.0  # 中距离：快2m/s
        elif dist > self.slot_threshold:
            speed_advantage = 1.0  # 接近：快1m/s
        else:
            speed_advantage = 0.5  # 非常近：快0.5m/s（确保能到达）
        
        target_v = ego_v + speed_advantage
        target_v = np.clip(target_v, 2.0, self.max_speed)
        
        # 位置更新
        new_a = a - target_v * np.sin(new_yaw) * dt
        new_b = b + target_v * np.cos(new_yaw) * dt
        
        return torch.tensor([new_a, new_b, new_yaw, target_v], dtype=torch.float32)

    def _approach_rendezvous(self, state: torch.Tensor, dt: float) -> torch.Tensor:
        """
        面向交互走廊的导航式接近（vNext重构版）
        
        道路感知机制：
        1. 使用NPC初始航向作为道路方向参考（假设NPC初始在道路上且方向正确）
        2. 这是一个通用启发式方法，适用于所有场景（前提：NPC初始位置合理）
        
        防震荡机制：
        1. 目标航向平滑：使用指数移动平均避免急剧变化
        2. 进度检测：如果持续无进展，判定目标不可达
        3. 不可达时切换到正常驾驶（沿道路方向行驶）
        """
        # 初始化NPC初始航向（只在第一次调用时设置）
        a, b, yaw, v = [x.item() for x in state[:4]]
        if self._initial_yaw is None:
            self._initial_yaw = yaw
            print(f"[AdversarialCoach] 记录初始航向: {np.degrees(yaw):.1f}°（作为道路方向参考）")
        
        # 如果目标已被判定为不可达，切换到沿道路正常驾驶
        if self._approach_unreachable or self.rendezvous_goal is None:
            return self._drive_along_road(state, dt)

        target_a = self.rendezvous_goal["target_a"]
        target_b = self.rendezvous_goal["target_b"]

        da = target_a - a
        db = target_b - b
        dist = np.sqrt(da ** 2 + db ** 2)
        self.last_slot_error = dist
        
        # === 进度检测：判断目标是否可达 ===
        if self._last_distance_to_target is not None:
            progress = self._last_distance_to_target - dist
            if progress < 0.1:  # 几乎没有接近目标
                self._no_progress_counter += 1
            else:
                self._no_progress_counter = max(0, self._no_progress_counter - 2)  # 有进展则减少计数
        self._last_distance_to_target = dist
        
        # 连续15步无进展 → 目标不可达
        if self._no_progress_counter > 15:
            if not self._approach_unreachable:
                print(f"[AdversarialCoach] 目标不可达（连续{self._no_progress_counter}步无进展），切换到沿道路行驶")
                self._approach_unreachable = True
            return self._drive_along_road(state, dt)

        # === 计算目标航向 ===
        raw_target_yaw = np.arctan2(-da, db)
        
        # === 道路约束：使用初始航向作为道路方向 ===
        # 道路方向：初始航向或其反向（选择更接近目标方向的）
        road_yaw_forward = self._initial_yaw
        road_yaw_backward = self._normalize_angle(self._initial_yaw + np.pi)
        
        diff_forward = abs(self._normalize_angle(raw_target_yaw - road_yaw_forward))
        diff_backward = abs(self._normalize_angle(raw_target_yaw - road_yaw_backward))
        road_yaw = road_yaw_forward if diff_forward < diff_backward else road_yaw_backward
        
        # 限制目标航向偏离道路方向不超过30度（比之前更严格）
        max_road_deviation = np.pi / 6  # 30度
        deviation_from_road = self._normalize_angle(raw_target_yaw - road_yaw)
        
        if abs(deviation_from_road) > max_road_deviation:
            clamped_deviation = np.clip(deviation_from_road, -max_road_deviation, max_road_deviation)
            target_yaw = self._normalize_angle(road_yaw + clamped_deviation)
        else:
            target_yaw = raw_target_yaw
        
        # === 目标航向平滑（防震荡核心）===
        alpha = 0.3  # 平滑系数，越小越平滑
        if self._smoothed_target_yaw is None:
            self._smoothed_target_yaw = target_yaw
        else:
            # 处理角度环绕
            yaw_diff_smooth = self._normalize_angle(target_yaw - self._smoothed_target_yaw)
            self._smoothed_target_yaw = self._normalize_angle(
                self._smoothed_target_yaw + alpha * yaw_diff_smooth
            )
        
        # 使用平滑后的目标航向
        yaw_diff = self._normalize_angle(self._smoothed_target_yaw - yaw)
        
        # === 转向控制 ===
        max_turn = self.max_steer_rate * dt
        delta_yaw = np.clip(yaw_diff, -max_turn, max_turn)
        new_yaw = yaw + delta_yaw

        # === 速度控制 ===
        # 大角度时降速，小角度时正常
        angle_factor = max(0.5, 1.0 - abs(yaw_diff) / np.pi)
        
        if dist > 30:
            target_v = min(v + 2.0, self.max_speed) * angle_factor
        elif dist > 15:
            target_v = min(v + 1.0, self.max_speed) * angle_factor
        else:
            target_v = max(self.base_speed, 3.0) * angle_factor

        new_a = a - target_v * np.sin(new_yaw) * dt
        new_b = b + target_v * np.cos(new_yaw) * dt

        return torch.tensor([new_a, new_b, new_yaw, target_v], dtype=torch.float32)
    
    def _drive_along_road(self, state: torch.Tensor, dt: float) -> torch.Tensor:
        """
        沿道路方向正常行驶（用于目标不可达时的兜底）
        
        使用初始航向作为道路方向，保持直线行驶
        """
        a, b, yaw, v = [x.item() for x in state[:4]]
        
        # 目标航向：沿道路方向（使用初始航向）
        if self._initial_yaw is not None:
            # 选择更接近当前航向的道路方向
            road_yaw_forward = self._initial_yaw
            road_yaw_backward = self._normalize_angle(self._initial_yaw + np.pi)
            
            diff_forward = abs(self._normalize_angle(yaw - road_yaw_forward))
            diff_backward = abs(self._normalize_angle(yaw - road_yaw_backward))
            target_yaw = road_yaw_forward if diff_forward < diff_backward else road_yaw_backward
        else:
            target_yaw = yaw  # 保持当前航向
        
        # 平滑转向到道路方向
        yaw_diff = self._normalize_angle(target_yaw - yaw)
        max_turn = self.max_steer_rate * dt * 0.5  # 更慢的转向
        delta_yaw = np.clip(yaw_diff, -max_turn, max_turn)
        new_yaw = yaw + delta_yaw
        
        # 保持适中速度
        target_v = min(max(v, self.base_speed), self.max_speed * 0.8)
        
        new_a = a - target_v * np.sin(new_yaw) * dt
        new_b = b + target_v * np.cos(new_yaw) * dt
        
        return torch.tensor([new_a, new_b, new_yaw, target_v], dtype=torch.float32)
    
    # ==================== v6.0: ENGAGE阶段 ====================
    
    def _is_engage_complete(self, state: torch.Tensor, ego_state: torch.Tensor, dt: float) -> bool:
        """判断对抗是否完成（v6.2: 使用生效策略）"""
        if self.engage_start_step is None:
            return False
        
        elapsed = (self.step_count - self.engage_start_step) * dt
        
        # 超时兜底
        if elapsed > self.max_engage_duration:
            return True
        
        # v6.2: 使用生效的策略
        effective_strategy = self._get_active_strategy()
        
        if effective_strategy in LONGITUDINAL_STRATEGIES:
            # 纵向策略：用时间判断
            return elapsed >= self.hold_duration
        
        elif effective_strategy == Strategy.SQUEEZE:
            # v6.2: squeeze特殊处理：压到分界线附近并保持一段时间
            _, lat = self._compute_longitudinal_lateral(state, ego_state)
            target_lat_abs = self.lane_width * 0.6
            at_target = abs(abs(lat) - target_lat_abs) < 0.3
            # 到达目标后保持hold_duration时间
            if at_target and elapsed >= self.hold_duration:
                return True
            return False
        
        elif effective_strategy in LATERAL_STRATEGIES:
            # 其他横向策略（cut_in, overtake）：进入主车道即完成
            _, lat = self._compute_longitudinal_lateral(state, ego_state)
            return abs(lat) < self.lane_width * 0.3
        
        return False
    
    def _execute_strategy(self, state: torch.Tensor, ego_state: torch.Tensor, 
                          dt: float) -> torch.Tensor:
        """执行对抗策略（v6.2: 使用生效策略，考虑兜底）"""
        # v6.2: 使用生效的策略（考虑兜底）
        effective_strategy = self._get_active_strategy()
        
        if effective_strategy == Strategy.SUDDEN_BRAKE:
            return self._sudden_brake(state, self.intensity, dt)
        elif effective_strategy == Strategy.GRADUAL_SLOW:
            return self._gradual_slow(state, self.intensity, dt)
        elif effective_strategy == Strategy.CUT_IN:
            return self._cut_in(state, ego_state, self.intensity, dt)
        elif effective_strategy == Strategy.SQUEEZE:
            return self._squeeze(state, ego_state, self.intensity, dt)
        elif effective_strategy == Strategy.AGGRESSIVE_FOLLOW:
            return self._aggressive_follow(state, ego_state, self.intensity, dt)
        elif effective_strategy == Strategy.OVERTAKE:
            return self._overtake(state, ego_state, self.intensity, dt)
        elif effective_strategy == Strategy.FOLLOW_LEADER:
            return self._follow_leader(state, ego_state, dt)
        else:
            return self._normal_drive(state, ego_state, dt, None)
    
    def _sudden_brake(self, state: torch.Tensor, intensity: float, dt: float) -> torch.Tensor:
        """急刹策略"""
        a, b, yaw, v = [x.item() for x in state[:4]]
        
        # 减速度：3-7 m/s²
        decel = 3.0 + intensity * 4.0
        new_v = max(v - decel * dt, 0.5)
        
        # 保持航向
        new_yaw = yaw
        
        # 位置更新
        new_a = a - new_v * np.sin(new_yaw) * dt
        new_b = b + new_v * np.cos(new_yaw) * dt
        
        return torch.tensor([new_a, new_b, new_yaw, new_v], dtype=torch.float32)
    
    def _gradual_slow(self, state: torch.Tensor, intensity: float, dt: float) -> torch.Tensor:
        """持续低速策略"""
        a, b, yaw, v = [x.item() for x in state[:4]]
        
        target_v = self.base_speed * (1.0 - intensity * 0.6)
        target_v = max(target_v, 1.0)
        
        if v > target_v:
            decel = 1.0 + intensity * 1.0
            new_v = max(v - decel * dt, target_v)
        else:
            new_v = v
        
        new_yaw = yaw
        
        new_a = a - new_v * np.sin(new_yaw) * dt
        new_b = b + new_v * np.cos(new_yaw) * dt
        
        return torch.tensor([new_a, new_b, new_yaw, new_v], dtype=torch.float32)
    
    def _cut_in(self, state: torch.Tensor, ego_state: torch.Tensor, 
                intensity: float, dt: float) -> torch.Tensor:
        """横向切入策略（v6.0版本）"""
        a, b, yaw, v = [x.item() for x in state[:4]]
        
        # 计算横向位置
        _, lat = self._compute_longitudinal_lateral(state, ego_state)
        
        # 计算到slot的距离（用于进度记录）
        slot_a, slot_b = self._get_target_slot(state, ego_state)
        dist_to_slot = np.sqrt((a - slot_a)**2 + (b - slot_b)**2)
        self.last_slot_error = dist_to_slot
        
        # 横移量
        max_shift = self.lateral_speed_max * dt * intensity
        if abs(lat) > self.lane_width * 0.5:
            target_shift = min(self.k_cutin_far * abs(lat), max_shift)
        else:
            target_shift = min(self.k_cutin_near * abs(lat), max_shift)
        target_shift = max(target_shift, 0.03)
        
        # yaw增量
        v_safe = max(v, 1.0)
        delta_yaw = target_shift / (v_safe * dt)
        if lat > 0:
            delta_yaw = abs(delta_yaw)  # 向左切入
        else:
            delta_yaw = -abs(delta_yaw)  # 向右切入
        
        delta_yaw = np.clip(delta_yaw, -self.max_steer_rate * dt, self.max_steer_rate * dt)
        new_yaw = yaw + delta_yaw
        new_v = min(v * 1.05, self.max_speed)
        
        new_a = a - new_v * np.sin(new_yaw) * dt
        new_b = b + new_v * np.cos(new_yaw) * dt
        
        return torch.tensor([new_a, new_b, new_yaw, new_v], dtype=torch.float32)
    
    def _squeeze(self, state: torch.Tensor, ego_state: torch.Tensor, 
                 intensity: float, dt: float) -> torch.Tensor:
        """
        横向逼近策略（v6.2：压到分界线附近并保持）
        
        目标：压到车道分界线附近（0.6倍车道宽度），而不是完全进入主车道。
        这样既能产生压迫感，又不会直接碰撞。
        """
        a, b, yaw, v = [x.item() for x in state[:4]]
        
        _, lat = self._compute_longitudinal_lateral(state, ego_state)
        
        # v6.2: 目标是压到分界线附近（0.6倍车道宽度），而不是完全进入主车道
        target_lat_abs = self.lane_width * 0.6
        current_lat_abs = abs(lat)
        
        # 计算到目标位置的误差
        lat_error = current_lat_abs - target_lat_abs
        
        if lat_error > 0.15:  # 还没压到位，继续逼近
            # 横移量：根据误差和强度计算
            max_shift = self.lateral_speed_max * dt * intensity
            target_shift = min(self.k_squeeze * lat_error, max_shift)
            target_shift = max(target_shift, 0.02)  # 最小移动量
            
            # squeeze方向：向主车道方向移动
            squeeze_direction = -1.0 if lat > 0 else 1.0
            v_safe = max(v, 1.0)
            delta_yaw = squeeze_direction * (target_shift / (v_safe * dt))
            delta_yaw = np.clip(delta_yaw, -self.max_steer_rate * dt, self.max_steer_rate * dt)
            
            new_yaw = yaw + delta_yaw
        elif lat_error < -0.15:  # 过度逼近了，稍微退回
            # 向外微调
            squeeze_direction = 1.0 if lat > 0 else -1.0
            v_safe = max(v, 1.0)
            retreat_shift = min(abs(lat_error) * 0.3, self.lateral_speed_max * dt * 0.3)
            delta_yaw = squeeze_direction * (retreat_shift / (v_safe * dt))
            delta_yaw = np.clip(delta_yaw, -self.max_steer_rate * dt * 0.5, self.max_steer_rate * dt * 0.5)
            
            new_yaw = yaw + delta_yaw
        else:
            # 已经在目标位置附近，保持航向
            new_yaw = yaw
        
        new_v = v  # 保持速度
        
        new_a = a - new_v * np.sin(new_yaw) * dt
        new_b = b + new_v * np.cos(new_yaw) * dt
        
        # 记录squeeze进度
        self.last_slot_error = lat_error
        
        return torch.tensor([new_a, new_b, new_yaw, new_v], dtype=torch.float32)
    
    def _aggressive_follow(self, state: torch.Tensor, ego_state: torch.Tensor,
                           intensity: float, dt: float) -> torch.Tensor:
        """激进跟随策略"""
        a, b, yaw, v = [x.item() for x in state[:4]]
        ego_v = ego_state[3].item()
        
        min_follow_dist = 2.0 + (1.0 - intensity) * 3.0
        distance = self._compute_distance(state, ego_state)
        
        if distance > min_follow_dist * 1.5:
            target_v = min(ego_v * 1.2, self.max_speed)
        elif distance < min_follow_dist:
            target_v = ego_v * 0.9
        else:
            target_v = ego_v * 1.05
        
        new_yaw = yaw
        
        new_a = a - target_v * np.sin(new_yaw) * dt
        new_b = b + target_v * np.cos(new_yaw) * dt
        
        return torch.tensor([new_a, new_b, new_yaw, target_v], dtype=torch.float32)
    
    def _overtake(self, state: torch.Tensor, ego_state: torch.Tensor, 
                  intensity: float, dt: float) -> torch.Tensor:
        """超车策略"""
        a, b, yaw, v = [x.item() for x in state[:4]]
        ego_v = ego_state[3].item()
        
        target_v = min(ego_v * (1.2 + intensity * 0.3), self.max_speed)
        
        _, lat = self._compute_longitudinal_lateral(state, ego_state)
        overtake_direction = -1.0 if lat > 0 else 1.0
        
        target_yaw = yaw + overtake_direction * 0.05 * intensity
        
        new_a = a - target_v * np.sin(target_yaw) * dt
        new_b = b + target_v * np.cos(target_yaw) * dt
        
        return torch.tensor([new_a, new_b, target_yaw, target_v], dtype=torch.float32)
    
    def _follow_leader(self, state: torch.Tensor, ego_state: torch.Tensor, 
                       dt: float) -> torch.Tensor:
        """跟随施压（降级策略）"""
        a, b, yaw, v = [x.item() for x in state[:4]]
        ego_v = ego_state[3].item()
        
        distance = self._compute_distance(state, ego_state)
        desired_gap = 3.0 + v * 0.5
        
        if distance > desired_gap * 1.2:
            target_v = min(ego_v * 1.1, self.max_speed)
        elif distance < desired_gap * 0.8:
            target_v = ego_v * 0.9
        else:
            target_v = ego_v
        
        new_yaw = yaw
        
        new_a = a - target_v * np.sin(new_yaw) * dt
        new_b = b + target_v * np.cos(new_yaw) * dt
        
        return torch.tensor([new_a, new_b, new_yaw, target_v], dtype=torch.float32)
    
    # ==================== v6.0: FOLLOW阶段 ====================

    def _find_lead_neighbor(self, state: torch.Tensor, neighbors: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """寻找前方最近的邻居（基于当前帧预测）"""
        if neighbors is None or len(neighbors) == 0:
            return None
        best = None
        best_long = None
        max_neighbors = min(len(neighbors), 8)  # 最多检查8个邻居
        for i in range(max_neighbors):
            try:
                n = neighbors[i]
                n_state = n[0] if len(n.shape) > 1 else n
                long, _ = self._compute_longitudinal_lateral(n_state, state)
                if long > 0 and (best_long is None or long < best_long):
                    best = n_state
                    best_long = long
            except (IndexError, RuntimeError):
                continue
        return best
    
    def _normal_drive(self, state: torch.Tensor, ego_state: torch.Tensor, 
                      dt: float, path: torch.Tensor, neighbors: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        正常驾驶（vNext增强版：优先使用NominalPolicy）
        
        vNext改进：
        - 优先使用NominalPolicy（IDM + MOBIL）
        - 退化到简化IDM
        """
        a, b, yaw, v = [x.item() for x in state[:4]]
        
        # vNext: 尝试使用NominalPolicy
        if self._nominal_policy is not None and VNEXT_MODULES_AVAILABLE:
            try:
                state_np = np.array([a, b, yaw, v])
                path_np = None
                if path is not None:
                    if isinstance(path, torch.Tensor):
                        path_np = path.detach().cpu().numpy()
                    else:
                        path_np = np.array(path)
                
                neighbors_np = None
                if neighbors is not None:
                    if isinstance(neighbors, torch.Tensor):
                        neighbors_np = neighbors.detach().cpu().numpy()
                    else:
                        neighbors_np = np.array(neighbors)
                
                result = self._nominal_policy.compute_action(
                    state=state_np,
                    path=path_np,
                    lead_vehicle=None,  # 由NominalPolicy内部查找
                    neighbors=neighbors_np,
                    dt=dt
                )
                return torch.tensor(result, dtype=torch.float32)
            except Exception as e:
                # NominalPolicy失败，退化到简化IDM
                pass
        
        # 退化：简化IDM实现
        # 航向来源（优先级：path > 历史yaw > 当前yaw）
        if path is not None and len(path) >= 2:
            target_yaw = self._follow_path_yaw(state, path)
        else:
            estimated = self._estimate_yaw_from_history()
            if estimated is not None:
                target_yaw = estimated
            else:
                target_yaw = yaw
        
        # 平滑转向
        yaw_diff = self._normalize_angle(target_yaw - yaw)
        delta_yaw = np.clip(yaw_diff, -self.max_steer_rate * dt * 0.5, self.max_steer_rate * dt * 0.5)
        new_yaw = yaw + delta_yaw
        
        # 速度控制：简化 IDM
        target_v = self.base_speed
        lead = self._find_lead_neighbor(state, neighbors)
        if lead is not None:
            gap_long, _ = self._compute_longitudinal_lateral(lead, state)
            lead_v = lead[3].item() if isinstance(lead[3], torch.Tensor) else lead[3]
            rel_v = lead_v - v  # 相对速度（正值表示前车更快）
            desired_gap = 2.0 + v * 0.6 + v * (-rel_v) / (2 * np.sqrt(self.max_acc * self.max_decel))
            desired_gap = max(desired_gap, 2.0)  # 最小安全距离
            if gap_long is not None and gap_long > 0:
                # IDM 公式：考虑相对速度项
                acc_cmd = self.max_acc * (1 - (v / max(self.max_speed, 1.0)) ** 4 - (desired_gap / max(gap_long, 0.5)) ** 2)
                target_v = max(v + acc_cmd * dt, 0.5)
            else:
                target_v = max(v * 0.9, 0.5)
        else:
            # 无前车：逐步靠近巡航速度
            if v < self.base_speed:
                target_v = min(self.base_speed, v + self.max_acc * dt)
            else:
                target_v = v
        target_v = np.clip(target_v, 0.5, self.max_speed)
        
        new_a = a - target_v * np.sin(new_yaw) * dt
        new_b = b + target_v * np.cos(new_yaw) * dt
        
        return torch.tensor([new_a, new_b, new_yaw, target_v], dtype=torch.float32)
    
    def _follow_path_yaw(self, state: torch.Tensor, path: torch.Tensor) -> float:
        """根据路径计算目标航向（Pure Pursuit风格）"""
        if path is None or len(path) < 2:
            return state[2].item()
        
        x = state[0].item()
        y = state[1].item()
        
        if isinstance(path, torch.Tensor):
            px = path[:, 0].detach().cpu().numpy()
            py = path[:, 1].detach().cpu().numpy()
        else:
            px = np.asarray(path)[:, 0]
            py = np.asarray(path)[:, 1]
        
        # 找最近点
        d2 = (px - x) ** 2 + (py - y) ** 2
        i0 = int(np.argmin(d2))
        
        # 前瞻点
        i1 = min(i0 + 10, len(px) - 1)
        
        dx = px[i1] - x
        dy = py[i1] - y
        
        return float(np.arctan2(-dx, dy))
    
    def _estimate_yaw_from_history(self) -> Optional[float]:
        """从位置历史估计航向"""
        if len(self.position_history) < 3:
            return None
        
        # 使用最近几帧的位移
        positions = list(self.position_history)[-5:]
        if len(positions) < 2:
            return None
        
        da = positions[-1][0] - positions[-3][0] if len(positions) >= 3 else positions[-1][0] - positions[0][0]
        db = positions[-1][1] - positions[-3][1] if len(positions) >= 3 else positions[-1][1] - positions[0][1]
        
        dist = np.sqrt(da**2 + db**2)
        if dist < 0.1:
            # 几乎没有移动，使用历史yaw的平均值
            if len(self.yaw_history) > 0:
                return float(np.mean(list(self.yaw_history)[-3:]))
            return None
        
        return float(np.arctan2(-da, db))
    
    # ==================== 交互保护 ====================
    
    def _apply_interaction_guard(self, current: torch.Tensor, target: torch.Tensor,
                                 neighbors: torch.Tensor, dt: float) -> torch.Tensor:
        """交互保护：防止与其他车辆碰撞"""
        if neighbors is None or len(neighbors) == 0:
            return target
        
        target = self._ensure_tensor(target)
        min_dist = float('inf')
        
        for i in range(min(len(neighbors), 8)):
            try:
                n_state = neighbors[i] if len(neighbors[i].shape) == 1 else neighbors[i][0]
                gap = self._compute_distance(target, n_state)
                min_dist = min(min_dist, gap)
            except:
                continue
        
        if min_dist < self.critical_distance:
            self.collision_detected = True
        
        if min_dist < self.safety_min_gap:
            # v6.0: 优先freeze位置，其次减速
            new_target = current.clone()  # freeze位置
            new_target[3] = max(current[3].item() * 0.5, 0.5)  # 减速
            self.last_shield_action = "local_guard_freeze"
            return new_target
        
        return target
    
    # ==================== 物理约束 ====================
    
    def _apply_physics_constraints(self, current: torch.Tensor, target: torch.Tensor, 
                                   dt: float) -> Tuple[torch.Tensor, List[str]]:
        """施加物理约束"""
        constraints = []
        
        a, b, yaw, v = [x.item() for x in current[:4]]
        target_a, target_b, target_yaw, target_v = [x.item() for x in target[:4]]
        
        # 速度约束
        delta_v = target_v - v
        if delta_v > self.max_acc * dt:
            delta_v = self.max_acc * dt
            constraints.append("acc_limited")
        elif delta_v < -self.max_decel * dt:
            delta_v = -self.max_decel * dt
            constraints.append("decel_limited")
        new_v = max(v + delta_v, 0.5)
        
        # 转向约束
        delta_yaw = self._normalize_angle(target_yaw - yaw)
        if abs(delta_yaw) > self.max_steer_rate * dt:
            delta_yaw = np.sign(delta_yaw) * self.max_steer_rate * dt
            constraints.append("steer_limited")
        new_yaw = yaw + delta_yaw
        
        # 横向加速度约束
        yaw_rate = delta_yaw / dt if dt > 0 else 0
        lateral_acc = abs(new_v * yaw_rate)
        if lateral_acc > self.max_lateral_acc:
            scale = self.max_lateral_acc / lateral_acc
            delta_yaw *= scale
            new_yaw = yaw + delta_yaw
            constraints.append("lateral_acc_limited")
        
        # v6.0: 位置重新计算（使用约束后的速度）
        avg_v = (v + new_v) / 2
        avg_yaw = yaw + delta_yaw / 2
        new_a = a - avg_v * np.sin(avg_yaw) * dt
        new_b = b + avg_v * np.cos(avg_yaw) * dt
        
        return torch.tensor([new_a, new_b, new_yaw, new_v], dtype=torch.float32), constraints
    
    # ==================== 反应时延 ====================
    
    def _get_delayed_ego_state(self, ego_state: torch.Tensor, dt: float) -> torch.Tensor:
        """获取延迟后的主车状态"""
        self.ego_state_buffer.append(ego_state.clone().detach())
        
        if self.reaction_delay <= 0:
            return ego_state
        
        delay_frames = int(self.reaction_delay / dt)
        if len(self.ego_state_buffer) > delay_frames:
            return self.ego_state_buffer[-delay_frames - 1]
        return self.ego_state_buffer[0]
    
    # ==================== 辅助函数 ====================
    
    def _compute_distance(self, state: torch.Tensor, ego_state: torch.Tensor) -> float:
        """计算欧氏距离"""
        dx = state[0].item() - ego_state[0].item()
        dy = state[1].item() - ego_state[1].item()
        return np.sqrt(dx**2 + dy**2)
    
    def _compute_longitudinal_lateral(self, state: torch.Tensor, 
                                       ego_state: torch.Tensor) -> Tuple[float, float]:
        """
        计算纵向和横向距离（v6.0核心）
        
        纵向：正=在前，负=在后
        横向：正=在右，负=在左
        """
        da = state[0].item() - ego_state[0].item()
        db = state[1].item() - ego_state[1].item()
        ego_yaw = ego_state[2].item()
        
        # 前向向量
        forward_a = -np.sin(ego_yaw)
        forward_b = np.cos(ego_yaw)
        
        # 右向向量
        right_a = np.cos(ego_yaw)
        right_b = np.sin(ego_yaw)
        
        longitudinal = da * forward_a + db * forward_b
        lateral = da * right_a + db * right_b
        
        return longitudinal, lateral
    
    def _normalize_angle(self, angle: float) -> float:
        """角度归一化到[-π, π]"""
        angle = np.fmod(angle + np.pi, 2 * np.pi)
        if angle < 0:
            angle += 2 * np.pi
        return angle - np.pi
    
    def _ensure_tensor(self, x) -> torch.Tensor:
        """确保输入是tensor"""
        if not isinstance(x, torch.Tensor):
            return torch.tensor(x, dtype=torch.float32)
        return x.float()
    
    def _constant_velocity(self, state: torch.Tensor, dt: float) -> torch.Tensor:
        """匀速直行"""
        a, b, yaw, v = [x.item() for x in state[:4]]
        new_a = a - v * np.sin(yaw) * dt
        new_b = b + v * np.cos(yaw) * dt
        return torch.tensor([new_a, new_b, yaw, v], dtype=torch.float32)
    
    # ==================== 统计 ====================
    
    def _update_statistics(self, state: torch.Tensor, ego_state: torch.Tensor, 
                           distance: float, dt: float):
        """更新统计信息"""
        self.min_distance = min(self.min_distance, distance)
        
        if self.last_ego_state is not None:
            delta_v = (ego_state[3] - self.last_ego_state[3]).item()
            ego_decel = -delta_v / dt if dt > 0 else 0
            if ego_decel > self.max_ego_decel:
                self.max_ego_decel = ego_decel
            
            yaw_diff = self._normalize_angle(
                (ego_state[2] - self.last_ego_state[2]).item()
            )
            steer_rate = abs(yaw_diff / dt) if dt > 0 else 0
            if steer_rate > self.max_ego_steer_rate:
                self.max_ego_steer_rate = steer_rate
    
    def _estimate_ego_intent(self, ego_state: torch.Tensor, last_ego_state: torch.Tensor, 
                             dt: float) -> Dict:
        """估计主车意图"""
        if last_ego_state is None:
            return {"intent": "unknown", "acc": None, "yaw_rate": None}
        
        delta_v = ego_state[3].item() - last_ego_state[3].item()
        acc = delta_v / dt if dt > 0 else 0
        
        delta_yaw = self._normalize_angle(ego_state[2].item() - last_ego_state[2].item())
        yaw_rate = delta_yaw / dt if dt > 0 else 0
        
        if acc < self.INTENT_TH_HARD_BRAKE:
            intent = "hard_braking"
        elif acc < self.INTENT_TH_BRAKE:
            intent = "braking"
        elif acc > self.INTENT_TH_ACCEL:
            intent = "accelerating"
        elif abs(yaw_rate) > self.INTENT_TH_TURN:
            intent = "lane_change_left" if yaw_rate > 0 else "lane_change_right"
        else:
            intent = "steady"
        
        return {
            "intent": intent,
            "acc": round(acc, 3),
            "yaw_rate": round(yaw_rate, 4)
        }
    
    # ==================== v6.0: 日志 ====================
    
    def _log_step(self, **kwargs):
        """记录每步日志（v6.0增强版）"""
        log_entry = {
            "frame_idx": kwargs.get("frame_idx"),
            "timestamp": kwargs.get("timestamp"),
            "phase": kwargs.get("phase"),
            "tactic": self._current_tactic or self._get_active_strategy().value,
            "slot_error": kwargs.get("slot_error"),
            "distance_to_ego": round(kwargs.get("distance_to_ego", 0), 2),
            "longitudinal": round(kwargs.get("longitudinal", 0), 2),
            "lateral": round(kwargs.get("lateral", 0), 2),
            "strategy": kwargs.get("strategy"),
            "constraints": kwargs.get("constraints", []),
            "decision_reason": kwargs.get("decision_reason"),
            "ego_intent": kwargs.get("ego_intent"),
            "rendezvous_goal": self.rendezvous_goal,
            "shield_action": self.last_shield_action,
            "engage_success": kwargs.get("phase") == "engage",
            "state": {
                "a": kwargs["state"][0].item() if kwargs.get("state") is not None else None,
                "b": kwargs["state"][1].item() if kwargs.get("state") is not None else None,
                "yaw": kwargs["state"][2].item() if kwargs.get("state") is not None else None,
                "v": kwargs["state"][3].item() if kwargs.get("state") is not None else None,
            } if kwargs.get("state") is not None else None,
            "final_state": {
                "a": kwargs["final_state"][0].item() if kwargs.get("final_state") is not None else None,
                "b": kwargs["final_state"][1].item() if kwargs.get("final_state") is not None else None,
                "yaw": kwargs["final_state"][2].item() if kwargs.get("final_state") is not None else None,
                "v": kwargs["final_state"][3].item() if kwargs.get("final_state") is not None else None,
            } if kwargs.get("final_state") is not None else None,
        }
        
        self.step_log.append(log_entry)
    
    def _log_event(self, event_type: str, timestamp: float, description: str):
        """记录事件日志"""
        self.event_counter += 1
        
        event = {
            "event_id": self.event_counter,
            "event_type": event_type,
            "timestamp": round(timestamp, 2),
            "step": self.step_count,
            "description": description,
            "strategy": self.strategy.value,
            "phase": self.phase
        }
        
        self.event_log.append(event)
        print(f"[AdversarialCoach] Event: {event_type} - {description}")

    def notify_shield_action(self, action: str, timestamp: Optional[float] = None):
        """由调度器调用，记录护盾动作"""
        self.last_shield_action = action
        if timestamp is not None:
            self._log_event("shield_action", timestamp, f"global_guard:{action}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息（v6.2增强）"""
        return {
            'strategy': self.original_strategy.value,
            'effective_strategy': self._get_effective_strategy().value,  # v6.2: 实际生效的策略
            'strategy_adjusted': self._strategy_adjusted,  # v6.2: 是否发生了策略调整
            'intensity': self.intensity,
            'triggered': self.triggered,
            'num_events': len(self.event_log),
            'final_phase': self.phase,
            'summary': {
                'min_distance': self.min_distance if self.min_distance != float('inf') else None,
                'max_ego_decel': self.max_ego_decel,
                'max_ego_steer_rate': self.max_ego_steer_rate,
                'collision': self.collision_detected
            },
            'config': self.config,
            'config_hash': self.config_hash,
            'reaction_delay': self.reaction_delay,
            'total_steps': self.step_count
        }
    
    def get_phase(self) -> str:
        """获取当前阶段（用于全局碰撞检查）"""
        return self.phase
    
    def get_step_log(self) -> List[Dict]:
        """获取step日志"""
        return self.step_log
    
    def get_event_log(self) -> List[Dict]:
        """获取event日志"""
        return self.event_log
    
    def get_meta(self, video_fps: float = 5.0) -> Dict:
        """获取meta信息（v6.2）"""
        return {
            "code_version": "v6.2",
            "config_hash": self.config_hash,
            "seed": self.seed,
            "reaction_delay": self.reaction_delay,
            "video_fps": video_fps,
            "total_frames": self.step_count,
            "state_machine": "APPROACH -> ENGAGE -> FOLLOW",
            "slot_params": {
                "threshold": self.slot_threshold,
                "long_offset": self.slot_long_offset
            },
            "v6.2_features": {
                "precondition_check": True,
                "smart_fallback": True,
                "squeeze_generalization": True
            },
            "strategy_info": {
                "original": self.original_strategy.value,
                "effective": self._get_effective_strategy().value,
                "adjusted": self._strategy_adjusted
            }
        }
    
    def reset(self):
        """重置状态（v6.2）"""
        self.state_history.clear()
        self.ego_history.clear()
        self.ego_state_buffer.clear()
        self.position_history.clear()
        self.yaw_history.clear()
        self.step_log.clear()
        self.event_log.clear()
        self.event_counter = 0
        self.initial_direction = None
        self.initial_position = None
        self.step_count = 0
        self.triggered = False
        self.min_distance = float('inf')
        self.max_ego_decel = 0.0
        self.max_ego_steer_rate = 0.0
        self.collision_detected = False
        self.last_ego_state = None
        self.phase = "approach"
        self.engage_start_step = None
        self.current_strategy = self.strategy
        self.last_slot_error = None
        self.last_decision_reason = None
        # v6.2: 重置前置条件检查相关状态
        self._fallback_strategy = None
        self._precondition_checked = False
        self._strategy_adjusted = False
        self._squeeze_target_lat = None
        self.interaction_corridor = None
        self.rendezvous_goal = None
        self._last_plan_step = -999
        self._current_tactic = None
        self.last_shield_action = None
        self._unreachable_logged = False
