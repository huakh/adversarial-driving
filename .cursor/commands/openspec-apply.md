---
name: /openspec-apply
id: openspec-apply
category: 对抗仿真
description: 实现对抗行为控制器的修改和优化
---

# 对抗行为实现指南

## 核心文件

| 文件 | 职责 |
|------|------|
| `behavior_selector.py` | 行为选择和速度计算 |
| `trajectory_sampler.py` | 轨迹采样和代价函数 |
| `position_analyzer.py` | 位置分析 |
| `kinematic_executor.py` | 运动学执行 |
| `hard_constraint_guard.py` | 硬约束保护 |
| `optimized_adversarial_controller.py` | 主控制器 |

## 运动学约定

**Ego vs NPC 运动学差异**:

| 实体 | a坐标更新 | b坐标更新 | 前进方向 |
|------|-----------|-----------|----------|
| **Ego** | `a += v * sin(yaw) * dt` | `b += v * cos(yaw) * dt` | `(+sin, +cos)` |
| **NPC** | `a -= v * sin(yaw) * dt` | `b += v * cos(yaw) * dt` | `(-sin, +cos)` |

**SplinePlanner yaw转换**:
- 输入: `yaw + π/2`
- 输出: `yaw - π/2`

## 核心原则

1. **位置优先于行为**: 速度决策基于位置关系
   - 前方NPC: 速度 ≤ Ego × 0.7 (始终减速)
   - 后方NPC: 速度 ≥ Ego + 2.0 (始终追赶)

2. **不直接修改位置**: 所有位置更新必须通过运动学公式

3. **代价函数设计**:
   - 前方NPC: 惩罚距离增加(×200)和速度过快(×50)
   - 后方NPC: 惩罚距离增加(×300)和速度过慢(×30)

## 禁止的操作

❌ 直接修改 `state[0]` 或 `state[1]` (位置)
❌ 使用 `constant_headaway` 生成NPC轨迹
❌ 前方NPC速度超过Ego
❌ 后方NPC速度低于Ego
❌ SLURM脚本中使用 `${BASH_SOURCE[0]}` 推断路径（SLURM会复制脚本到临时目录执行）

## 允许的操作

✅ 通过运动学公式计算新位置
✅ 调整速度和yaw来影响轨迹
✅ 在代价函数中惩罚不良轨迹
✅ 使用 `_predict_constant_npc` 作为fallback
✅ SLURM脚本中使用绝对路径：`HUGSIM_ROOT="/home/huakanghui/code/HUGSIM"`

## 验证步骤

```bash
# 运行仿真
cd /home/huakanghui/code/HUGSIM
python workdir/adversarial_impl/run_adversarial.py \
  --scenario_path workdir/configs/adversarial_scenarios/adversarial_config_nc167_1.yaml \
  --base_path configs/base/hugsim.yaml \
  --camera_path configs/camera/base.yaml \
  --kinematic_path configs/kinematic/hugsim.yaml \
  --ad ltf

# 分析结果
python3 -c "
import pickle
import numpy as np

with open('outputs/simulation/ltf/adversarial_config_nc167_1/data.pkl', 'rb') as f:
    data = pickle.load(f)

frames = data[0]['frames']
for npc_id in [0, 1]:
    distances = []
    for frame in frames:
        ego_box = frame.get('ego_box', [])
        obj_boxes = frame.get('obj_boxes', [])
        if ego_box and len(obj_boxes) > npc_id:
            dist = np.sqrt((ego_box[0]-obj_boxes[npc_id][0])**2 + 
                          (ego_box[1]-obj_boxes[npc_id][1])**2)
            distances.append(dist)
    if distances:
        print(f'NPC{npc_id}: 初始={distances[0]:.1f}m, 最终={distances[-1]:.1f}m')
        if distances[-1] < distances[0]:
            print('  ✓ 接近Ego')
        else:
            print('  ✗ 远离Ego')
"
```

## 验证指标

| 指标 | 目标 |
|------|------|
| 前方NPC速度 | < Ego速度 × 0.7 |
| 后方NPC速度 | > Ego速度 + 2.0 |
| 距离变化 | 减小（接近Ego） |
| 无穿模 | NPC间距 > 3.5m |
| 最小速度 | v ≥ 2.0 m/s |

## 参考文档

- `workdir/优化对抗行为方案设计.md` - 完整设计文档
- `workdir/方案要求prompt.md` - 需求定义
- `sim/utils/agent_controller.py` - 原生AttackPlanner参考
