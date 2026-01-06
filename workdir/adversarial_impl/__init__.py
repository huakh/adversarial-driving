# -*- coding: utf-8 -*-
"""
对抗驾驶行为控制器模块 (v2.0 - 模块化重构版)

基于刘震博士论文《面向自动驾驶测试的对抗驾驶行为生成方法研究》的思想实现

模块架构:
- position_analyzer: 位置分析模块
- behavior_selector: 行为选择模块
- trajectory_generator: 轨迹生成模块
- adversarial_controller: 主控制器 (HUGSIM接口)
- multi_agent_coordinator: 多车协调模块

保留模块 (高质量，直接复用):
- lane_graph: 车道图导航（Dijkstra路径规划）
- nominal_policy: 正常驾驶策略（IDM + MOBIL）
- safety_shield: 全局安全护盾
- frenet: Frenet坐标系工具
"""

# ============================================================
# 新模块化架构 (v2.0)
# ============================================================

# 位置分析模块
from .position_analyzer import (
    PositionAnalyzer,
    RelativePosition,
    PositionInfo
)

# 行为选择模块
from .behavior_selector import (
    BehaviorSelector,
    AdversarialBehavior,
    BehaviorPhase,
    BehaviorPlan
)

# 轨迹生成模块
from .trajectory_generator import (
    TrajectoryGenerator,
    Trajectory,
    PhysicsConstraints
)

# 轨迹安全检查模块
from .trajectory_safety import (
    TrajectorySafety,
    SafetyResult,
    ViolationType
)

# 多车协调模块
from .multi_agent_coordinator import (
    MultiAgentCoordinator,
    NPCRole,
    CoordinationPlan,
    NPCInfo
)

# 主控制器 (HUGSIM接口)
from .adversarial_controller import AdversarialController

# ============================================================
# 保留的高质量模块
# ============================================================

try:
    from .lane_graph import LaneGraph, LaneNode, RoutePlan
    from .nominal_policy import NominalPolicy, NominalController, IDMParams, MOBILParams
    from .safety_shield import GlobalSafetyShield, CollisionMode, InteractionGuard
    from .frenet import FrenetConverter, FrenetState, compute_relative_position
    
    _LEGACY_MODULES_AVAILABLE = True
except ImportError as e:
    _LEGACY_MODULES_AVAILABLE = False
    print(f"[adversarial_impl] Warning: Some legacy modules not available: {e}")

# ============================================================
# 旧版兼容 (已归档)
# ============================================================

# 旧版 coach.py 已归档为 coach_deprecated.py
# AdversarialCoach 现在是 AdversarialController 的别名
_LEGACY_COACH_AVAILABLE = False
AdversarialCoach = AdversarialController  # 向后兼容

# ============================================================
# 导出列表
# ============================================================

__all__ = [
    # 新模块化架构 (v2.0)
    'PositionAnalyzer', 'RelativePosition', 'PositionInfo',
    'BehaviorSelector', 'AdversarialBehavior', 'BehaviorPhase', 'BehaviorPlan',
    'TrajectoryGenerator', 'Trajectory', 'PhysicsConstraints',
    'TrajectorySafety', 'SafetyResult', 'ViolationType',
    'MultiAgentCoordinator', 'NPCRole', 'CoordinationPlan', 'NPCInfo',
    'AdversarialController',
    
    # 保留的高质量模块
    'LaneGraph', 'LaneNode', 'RoutePlan',
    'NominalPolicy', 'NominalController', 'IDMParams', 'MOBILParams',
    'GlobalSafetyShield', 'CollisionMode', 'InteractionGuard',
    'FrenetConverter', 'FrenetState', 'compute_relative_position',
    
    # 旧版兼容
    'AdversarialCoach',
]

# 版本信息
__version__ = '2.0.0'
__author__ = 'HUGSIM Team'
