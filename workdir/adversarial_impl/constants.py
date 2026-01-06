# -*- coding: utf-8 -*-
"""
constants.py - 对抗行为系统常量定义

v8.9: 统一定义所有模块共用的常量，避免不一致
"""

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
MAX_ACCEL = 5.0  # m/s²
MAX_DECEL = 6.0  # m/s²
MAX_EMERGENCY_DECEL = 8.0  # m/s²

# ===== 碰撞检测阈值 =====
# 实际碰撞检测阈值
COLLISION_DETECTION_THRESHOLD = 3.0  # m

# 轨迹碰撞预测阈值
TRAJECTORY_COLLISION_THRESHOLD = 3.5  # m

# ===== 安全距离 =====
# SafetyShield触发减速距离
SAFETY_MIN_GAP = 12.0  # m

# SafetyShield触发紧急避让距离
SAFETY_CRITICAL_GAP = 6.0  # m

# ===== 车道参数 =====
LANE_WIDTH = 3.5  # m

# ===== 时间参数 =====
DEFAULT_DT = 0.2  # s
PREDICTION_HORIZON = 3.0  # s (轨迹预测时域)

# ===== 行为参数 =====
CHASE_SPEED_OFFSET = 5.0  # m/s (追赶时比ego快多少)
BLOCK_TARGET_OFFSET = -2.0  # m/s (阻挡时比ego慢多少)
BRAKE_TARGET_SPEED = 5.0  # m/s

# ===== 位置分类阈值 =====
LONGITUDINAL_THRESHOLD = 5.0  # m
LATERAL_THRESHOLD = 1.5  # m
FAR_DISTANCE_THRESHOLD = 80.0  # m

# ===== 避让参数 =====
MAX_LATERAL_OFFSET = 3.0  # m (紧急避让最大横向偏移)
