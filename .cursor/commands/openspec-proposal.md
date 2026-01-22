---
name: /openspec-proposal
id: openspec-proposal
category: 对抗仿真
description: 分析对抗行为问题并提出修复方案
---

# 对抗行为问题分析指南

## 分析流程

### 1. 读取仿真数据

```python
import pickle
import numpy as np

with open('outputs/simulation/ltf/adversarial_config_nc167_1/data.pkl', 'rb') as f:
    data = pickle.load(f)

frames = data[0]['frames']
print(f'总帧数: {len(frames)}')
```

### 2. 分析NPC-Ego距离变化

```python
for npc_id in [0, 1]:
    distances = []
    for frame in frames:
        ego_box = frame.get('ego_box', [])
        obj_boxes = frame.get('obj_boxes', [])
        if ego_box and len(obj_boxes) > npc_id:
            dist = np.sqrt((ego_box[0]-obj_boxes[npc_id][0])**2 + 
                          (ego_box[1]-obj_boxes[npc_id][1])**2)
            distances.append(dist)
    
    print(f'NPC{npc_id}: 初始={distances[0]:.1f}m, '
          f'最小={min(distances):.1f}m, 最终={distances[-1]:.1f}m')
```

### 3. 分析速度变化

```python
for i, frame in enumerate(frames[::5]):
    ego_box = frame.get('ego_box', [])
    obj_boxes = frame.get('obj_boxes', [])
    if ego_box and obj_boxes:
        ego_yaw = ego_box[5] if len(ego_box) > 5 else 0
        # 计算纵向距离判断前后位置
        for j, obj in enumerate(obj_boxes):
            da = obj[0] - ego_box[0]
            db = obj[1] - ego_box[1]
            forward_a = np.sin(ego_yaw)
            forward_b = np.cos(ego_yaw)
            longitudinal = da * forward_a + db * forward_b
            print(f'帧{i*5}: NPC{j} 纵向={longitudinal:.1f}m')
```

## 常见问题诊断

### 问题1: 前方NPC加速离开

**现象**: 前方NPC距离持续增加

**检查点**:
1. `behavior_selector.py::_compute_target_speed` 是否限制了前方NPC速度
2. 前方NPC速度是否 ≤ Ego速度 × 0.7

**修复方向**:
```python
if is_ahead:
    target = max(ego_v * 0.4, MIN_SPEED)
    return min(target, ego_v * 0.7)  # 确保始终低于Ego
```

### 问题2: 后方NPC跟丢

**现象**: 后方NPC距离持续增加

**检查点**:
1. `behavior_selector.py::_compute_target_speed` 追赶速度是否足够
2. 后方NPC速度是否 ≥ Ego速度 + 2.0

**修复方向**:
```python
if is_behind:
    target = ego_v + CHASE_SPEED_OFFSET * distance_factor
    return max(min(target, 35.0), ego_v + 2.0)  # 确保始终高于Ego
```

### 问题3: NPC运动方向错误

**现象**: NPC朝错误方向移动

**检查点**:
1. 是否使用了 `constant_headaway`（它使用Ego运动学）
2. SplinePlanner yaw转换是否正确

**修复方向**:
```python
# 使用 _predict_constant_npc 替代 constant_headaway
def _predict_constant_npc(self, state, n_steps, dt):
    for i in range(n_steps):
        a = a - v * np.sin(yaw) * dt  # NPC运动学: -sin
        b = b + v * np.cos(yaw) * dt
```

### 问题4: 穿模现象

**现象**: NPC互相穿透

**检查点**:
1. `hard_constraint_guard.py` 碰撞检测阈值
2. 轨迹预测步数

**修复方向**:
```python
npc_collision_threshold = 5.0  # 增大阈值
trajectory_prediction_steps = 8  # 增加预测步数
```

### 问题5: 单NPC后方只追赶不超车 (v17.0)

**现象**: 单NPC在Ego后方时，持续追赶但从不执行超车阻挡

**检查点**:
1. `multi_agent_coordinator.py::_assign_single_role` 角色分配
2. `behavior_selector.py` BLOCKER在后方时的行为转换逻辑

**修复方向**:
```python
# multi_agent_coordinator.py
def _assign_single_role(self, npc_info):
    if pos == RelativePosition.BEHIND:
        role = NPCRole.BLOCKER  # 改为BLOCKER（原为CHASER）

# behavior_selector.py - BLOCKER行为序列
return [CHASE, FOLLOW_CLOSE, CUTIN, BRAKE, BLOCK]  # 完整序列

# behavior_selector.py - 后方行为转换
if longitudinal <= 0:  # 在后方
    if distance > 22.5:
        return CHASE
    elif distance > 7.5:
        return FOLLOW_CLOSE
    elif npc_v > ego_v * 1.1:
        return CUTIN  # 速度够快时超车
    else:
        return FOLLOW_CLOSE
```

## 代价函数分析

检查 `trajectory_sampler.py::_compute_attack_cost`:

```python
# 前方NPC代价
if is_ahead:
    if dist_change > 0:
        dist_penalty = dist_change * 200.0  # 惩罚距离增加
    if npc_speed > ego_speed:
        speed_penalty = (npc_speed - ego_speed) * 50.0  # 惩罚速度过快

# 后方NPC代价  
else:
    if dist_change > 0:
        dist_penalty = dist_change * 300.0  # 惩罚距离增加
    if npc_speed < ego_speed:
        speed_penalty = (ego_speed - npc_speed) * 30.0  # 惩罚速度过慢
```

## 核心文件检查清单

| 文件 | 检查点 |
|------|--------|
| `multi_agent_coordinator.py` | `_assign_single_role` 单NPC角色分配 |
| `behavior_selector.py` | BLOCKER角色行为序列和转换条件 |
| `behavior_selector.py` | `_compute_target_speed` 位置优先逻辑 |
| `trajectory_sampler.py` | `_compute_attack_cost` 代价权重 |
| `trajectory_sampler.py` | `_fallback_constant_headaway` 运动学 |
| `position_analyzer.py` | 使用 ego_prediction 确定方向 |
| `hard_constraint_guard.py` | 碰撞检测阈值 |

## 参考文档

- `workdir/优化对抗行为方案设计.md` - 完整设计文档
- `workdir/方案要求prompt.md` - 需求定义
