# -*- coding: utf-8 -*-
"""
constants.py - 对抗行为系统常量定义

v8.9: 统一定义所有模块共用的常量，避免不一致
v23.0: 添加统一的行为类型枚举，消除重复定义
"""

from enum import Enum


# ===== v23.0: 统一行为类型枚举 =====
# 所有模块应从此处导入，避免重复定义
class BehaviorType(Enum):
    """
    统一行为类型枚举
    
    v23.0: 从constants.py统一导出，消除trajectory_sampler和trajectory_evaluator中的重复定义
    """
    CHASE = "chase"              # 加速追赶
    FOLLOW_CLOSE = "follow_close"  # 贴近跟随
    CUTIN = "cutin"              # 别车
    BRAKE = "brake"              # 前方减速
    SQUEEZE = "squeeze"          # 侧方挤压
    BLOCK = "block"              # 持续阻挡
    NOMINAL = "nominal"          # 正常驾驶
    APPROACH = "approach"        # 接近交互走廊

# ===== 速度约束 =====
# v8.13: 统一最小速度为2.0m/s，符合需求11（禁止停车阻挡）
# 对抗行为最小速度（正常对抗时）
MIN_ADVERSARIAL_SPEED = 2.0  # m/s

# 碰撞避让最小速度 - 统一为2.0
MIN_COLLISION_AVOID_SPEED = 2.0  # m/s

# 紧急避让最小速度 - 仅在极端紧急情况下允许更低
MIN_EMERGENCY_SPEED = 0.5  # m/s (紧急避让临时允许)

# 全局保护最小速度（统一为2.0）
MIN_GLOBAL_SPEED = 2.0  # m/s

# ===== 加速度约束 =====
# v20.0: 扩大加速度范围以支持更激进的追赶和减速
# v29.0: 进一步提高加速度，允许更激进的追赶
MAX_ACCEL = 8.0  # m/s² - v29.0: 从6.0提高到8.0
MAX_DECEL = 7.0  # m/s² - v20.0: 从6.0提高
MAX_EMERGENCY_DECEL = 9.0  # m/s²

# ===== v20.0: 转向率约束 =====
# 进一步提高转向率以支持侧方场景大角度转向（如十字路口侧方NPC追赶ego）
MAX_YAW_RATE = 0.8  # rad/s (约46度/s) - v20.0: 从0.7提高
MAX_YAW_RATE_LATERAL = 1.0  # rad/s (约57度/s) - v20.0: 从0.8提高

# ===== 碰撞检测阈值 =====
# 实际碰撞检测阈值
COLLISION_DETECTION_THRESHOLD = 3.0  # m

# 轨迹碰撞预测阈值
TRAJECTORY_COLLISION_THRESHOLD = 3.5  # m

# ===== 安全距离 =====
# v9.0: 降低安全距离阈值，允许更近距离的对抗
# SafetyShield触发减速距离
SAFETY_MIN_GAP = 5.0   # v9.0: 从 12.0 降低到 5.0 m

# SafetyShield触发紧急避让距离
SAFETY_CRITICAL_GAP = 3.0  # v9.0: 从 6.0 降低到 3.0 m

# ===== 车道参数 =====
LANE_WIDTH = 3.5  # m

# ===== 时间参数 =====
DEFAULT_DT = 0.2  # s
PREDICTION_HORIZON = 3.0  # s (轨迹预测时域)

# ===== 行为参数 =====
# v20.0: 提高追赶速度偏移，解决无法达到超车条件的问题
# v29.0: 进一步提高追赶速度，确保后方NPC能追上高速Ego
CHASE_SPEED_OFFSET = 18.0  # m/s (追赶时比ego快多少) - v29.0: 从15.0提高到18.0
BLOCK_TARGET_OFFSET = -3.0  # m/s (阻挡时比ego慢多少) - v20.0: 从-2.0提高
BRAKE_TARGET_SPEED = 4.0  # m/s - v20.0: 从5.0降低

# v25.0更新: 强制超车时机参数（放宽条件）
FORCE_CUTIN_AFTER_CHASE = 4.0  # v25.0: 从3.0增加到4.0秒（给更多追赶时间）
FORCE_CUTIN_AFTER_FOLLOW = 3.0  # v25.0: 从2.0增加到3.0秒（给更多贴近时间）

# v25.0新增: 累计对抗时间阈值（不因行为切换而重置）
FORCE_OVERTAKE_THRESHOLD = 5.0  # s (累计对抗超过此时间后强制超车)

# ===== 位置分类阈值 =====
LONGITUDINAL_THRESHOLD = 8.0   # v9.0: 从 5.0 增加到 8.0 m
LATERAL_THRESHOLD = 2.5        # v9.0: 从 1.5 增加到 2.5 m
FAR_DISTANCE_THRESHOLD = 150.0 # v9.0: 从 80.0 增加到 150.0 m (更远距离仍追赶)

# ===== 避让参数 =====
MAX_LATERAL_OFFSET = 3.0  # m (紧急避让最大横向偏移)
