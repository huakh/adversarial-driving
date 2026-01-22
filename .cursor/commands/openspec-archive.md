---
name: /openspec-archive
id: openspec-archive
category: 对抗仿真
description: 验证和归档对抗行为修复
---

# 对抗行为验证归档指南

## 验证流程

### 1. 运行仿真

```bash
cd /home/huakanghui/code/HUGSIM
python workdir/adversarial_impl/run_adversarial.py \
  --scenario_path workdir/configs/adversarial_scenarios/adversarial_config_nc167_1.yaml \
  --base_path configs/base/hugsim.yaml \
  --camera_path configs/camera/base.yaml \
  --kinematic_path configs/kinematic/hugsim.yaml \
  --ad ltf
```

### 2. 检查关键指标

```python
import pickle
import numpy as np
import json

# 读取数据
with open('outputs/simulation/ltf/adversarial_config_nc167_1/data.pkl', 'rb') as f:
    data = pickle.load(f)

frames = data[0]['frames']
print(f'总帧数: {len(frames)}')

# 检查每个NPC
for npc_id in [0, 1]:
    distances = []
    speeds = []
    ego_speeds = []
    positions = []  # 判断前后
    
    for frame in frames:
        ego_box = frame.get('ego_box', [])
        obj_boxes = frame.get('obj_boxes', [])
        if not ego_box or len(obj_boxes) <= npc_id:
            continue
            
        obj = obj_boxes[npc_id]
        dist = np.sqrt((ego_box[0]-obj[0])**2 + (ego_box[1]-obj[1])**2)
        distances.append(dist)
        
        # 计算纵向距离（正=前方，负=后方）
        ego_yaw = ego_box[5] if len(ego_box) > 5 else 0
        da = obj[0] - ego_box[0]
        db = obj[1] - ego_box[1]
        longitudinal = da * np.sin(ego_yaw) + db * np.cos(ego_yaw)
        positions.append('前方' if longitudinal > 0 else '后方')
    
    print(f'\n=== NPC{npc_id} ===')
    print(f'初始距离: {distances[0]:.1f}m')
    print(f'最小距离: {min(distances):.1f}m')
    print(f'最终距离: {distances[-1]:.1f}m')
    print(f'初始位置: {positions[0]}')
    
    # 判断对抗效果
    if distances[-1] < distances[0]:
        print('✓ 距离减小（接近Ego）')
    else:
        print('✗ 距离增加（远离Ego）')
```

### 3. 验证硬约束

```python
# 检查穿模
min_npc_dist = float('inf')
for frame in frames:
    obj_boxes = frame.get('obj_boxes', [])
    if len(obj_boxes) >= 2:
        d = np.sqrt((obj_boxes[0][0]-obj_boxes[1][0])**2 + 
                   (obj_boxes[0][1]-obj_boxes[1][1])**2)
        min_npc_dist = min(min_npc_dist, d)

print(f'\nNPC间最小距离: {min_npc_dist:.1f}m')
if min_npc_dist > 3.5:
    print('✓ 无NPC穿模')
else:
    print('✗ 存在NPC穿模风险')

# 检查最小速度
# ...根据数据格式补充
```

## 验证指标清单

| 指标 | 目标 | 状态 |
|------|------|------|
| 前方NPC距离减小 | 距离变化 < 0 | □ |
| 后方NPC距离减小 | 距离变化 < 0 | □ |
| 前方NPC速度限制 | < Ego × 0.7 | □ |
| 后方NPC速度限制 | > Ego + 2.0 | □ |
| 无NPC穿模 | 间距 > 3.5m | □ |
| 最小速度 | v ≥ 2.0 m/s | □ |
| 最大速度 | v ≤ 35.0 m/s | □ |
| 轨迹连续性 | 位移 < 4m/帧 | □ |

## 归档内容

验证通过后，记录以下信息：

1. **配置快照**:
   - 场景配置文件路径
   - NPC初始位置和速度
   - 仿真参数

2. **结果指标**:
   - 各NPC初始/最终距离
   - 最小距离
   - 碰撞/险情事件

3. **修复内容**:
   - 修改的文件和函数
   - 关键参数变更
   - 代价权重调整

## 文档更新

归档后更新以下文档：

- `workdir/优化对抗行为方案设计.md` - 添加验证记录
- 输出目录下保存:
  - `data.pkl` - 仿真数据
  - `adversarial_stats.json` - 对抗统计
  - `eval.json` - 评估结果

## 常见归档问题

### 距离增加而非减小

不满足归档条件，需要检查：
1. 速度计算逻辑是否正确
2. 代价函数权重是否合理
3. 位置判断是否准确

### 存在穿模

不满足归档条件，需要检查：
1. 碰撞检测阈值
2. 轨迹预测步数
3. 硬约束守卫是否生效

### 速度超限

不满足归档条件，需要检查：
1. 速度上下限约束
2. 硬约束守卫配置
