# HUGSIM 对抗行为控制器实现总结 (v3.0)

## 一、代码文件清单与作用

### 1.1 核心模块（基于 SplinePlanner 的优化实现）

| 文件 | 作用 | 状态 |
|------|------|------|
| `optimized_adversarial_controller.py` | **主控制器** - 整合所有子模块，提供 HUGSIM 兼容接口 | ✅ 核心 |
| `trajectory_sampler.py` | **轨迹采样** - 复用 HUGSIM 原生 SplinePlanner 生成候选轨迹 | ✅ 核心 |
| `trajectory_evaluator.py` | **轨迹评估** - 多目标代价函数评估和选择最优轨迹 | ✅ 核心 |
| `kinematic_executor.py` | **运动学执行** - 严格按 HUGSIM 运动学公式更新位置 | ✅ 核心 |
| `hard_constraint_guard.py` | **硬约束保护** - 执行层最后防线，确保不违反硬约束 | ✅ 核心 |
| `behavior_selector.py` | **行为选择** - 根据场景选择对抗策略 | ✅ 核心 |
| `position_analyzer.py` | **位置分析** - 分析 NPC 与 ego 的相对位置关系 | ✅ 核心 |

### 1.2 集成模块

| 文件 | 作用 | 状态 |
|------|------|------|
| `plan_adversarial.py` | **调度器** - HUGSIM planner 副本，集成对抗控制器调度 | ✅ 集成 |
| `hug_sim_adversarial.py` | **环境** - HUGSIM 环境副本，集成静态障碍物点云传递 | ✅ 集成 |
| `run_adversarial.py` | **入口** - 对抗仿真运行脚本 | ✅ 集成 |

### 1.3 工具模块

| 文件 | 作用 | 状态 |
|------|------|------|
| `lane_graph.py` | **车道图** - Dijkstra 路径规划和道路边界查询 | ✅ 工具 |
| `safety_shield.py` | **安全护盾** - 全局碰撞检测和解决 | ✅ 工具 |
| `multi_agent_coordinator.py` | **多车协调** - NPC 角色分配和空间约束 | ✅ 工具 |
| `nominal_policy.py` | **正常驾驶** - IDM + MOBIL 跟驰换道策略 | ✅ 工具 |
| `road_boundary_estimator.py` | **边界估计** - 无 HD 地图时的道路边界估计 | ✅ 工具 |
| `frenet.py` | **Frenet坐标** - 坐标系转换工具 | ✅ 工具 |
| `constants.py` | **常量定义** - 全局参数常量 | ✅ 工具 |

### 1.4 已删除的冗余文件

| 文件 | 删除原因 |
|------|----------|
| `adversarial_controller.py` | 已被 `OptimizedAdversarialController` 完全替代 |
| `trajectory_generator.py` | 已被 `TrajectorySampler` 替代，且包含直接修改位置的问题代码 |
| `trajectory_safety.py` | 功能已整合到 `TrajectoryEvaluator` 和 `HardConstraintGuard` |
| `coach.py.bak` | 备份文件，无用 |
| `coach_deprecated.py` | 已废弃的旧版实现 |
| `debug_env.py` | 调试工具，非核心 |
| `health_check.py` | 健康检查工具，非核心 |

---

## 二、模块耦合关系

```
┌─────────────────────────────────────────────────────────────────────┐
│                      run_adversarial.py                              │
│                       (仿真入口脚本)                                  │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   hug_sim_adversarial.py                             │
│              (HUGSIM 环境副本，传递静态障碍物点云)                    │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    plan_adversarial.py                               │
│         (Planner 调度器，加载控制器，全局安全护盾)                    │
│  ├── GlobalSafetyShield (全局碰撞检测)                               │
│  ├── GlobalHardConstraintGuard (全局硬约束保护)                      │
│  ├── MultiAgentCoordinator (多车协调角色分配)                        │
│  └── LaneGraph (车道图边界查询)                                      │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│               OptimizedAdversarialController                         │
│                   (优化后的主控制器)                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌───────────────┐     ┌───────────────┐     ┌───────────────────┐  │
│  │ Position      │     │ Behavior      │     │ Trajectory        │  │
│  │ Analyzer      │ ──▶ │ Selector      │ ──▶ │ Sampler           │  │
│  │ (位置分析)    │     │ (行为选择)    │     │ (SplinePlanner)   │  │
│  └───────────────┘     └───────────────┘     └───────────────────┘  │
│                                                        │              │
│                                                        ▼              │
│                                              ┌───────────────────┐   │
│                                              │ Trajectory        │   │
│                                              │ Evaluator         │   │
│                                              │ (轨迹评估+选择)   │   │
│                                              └───────────────────┘   │
│                                                        │              │
│                              ┌─────────────────────────┘              │
│                              ▼                                        │
│                    ┌───────────────────┐                             │
│                    │ Kinematic         │                             │
│                    │ Executor          │                             │
│                    │ (运动学执行)      │                             │
│                    └───────────────────┘                             │
│                              │                                        │
│                              ▼                                        │
│                    ┌───────────────────┐                             │
│                    │ Hard Constraint   │                             │
│                    │ Guard             │                             │
│                    │ (硬约束保护)      │                             │
│                    └───────────────────┘                             │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 三、是否满足设计要求

### 3.1 核心设计原则检查

| 原则 | 实现状态 | 说明 |
|------|----------|------|
| **采样+优化范式** | ✅ 满足 | `TrajectorySampler` 复用 HUGSIM 原生 `SplinePlanner` |
| **严格运动学约束** | ✅ 满足 | `KinematicExecutor` 禁止直接修改位置，只通过运动学公式更新 |
| **硬边界约束** | ✅ 满足 | `HardConstraintGuard` 和 `TrajectoryEvaluator` 双重保护 |
| **分层安全机制** | ✅ 满足 | 规划层软约束 + 执行层硬约束 |
| **GUI参数极简** | ✅ 满足 | 仅暴露 `initial_speed`，其余使用默认值 |

### 3.2 关键特性检查

| 特性 | 实现状态 | 代码位置 |
|------|----------|----------|
| **exec_traj 缓存机制** | ✅ 满足 | `TrajectorySampler.exec_traj` + `exec_pointer` |
| **yaw ±π/2 偏移** | ✅ 满足 | `TrajectorySampler._generate_trajectories()` |
| **constant_headaway 兜底** | ✅ 满足 | `TrajectorySampler._fallback_constant_headaway()` |
| **静态障碍物检测** | ✅ 满足 | `HardConstraintGuard._check_static_collision()` |
| **多车协调** | ✅ 满足 | `MultiAgentCoordinator` + 角色分配 |

---

## 四、错误实现剔除情况

### 4.1 已剔除的直接位置修改代码

| 原位置 | 问题模式 | 修复方式 |
|--------|----------|----------|
| `safety_shield.py::_slow_down` | `result[0] = ...` 直接修改位置 | 改为 `_executor.recompute_position()` |
| `safety_shield.py::_emergency_avoid` | `result[0/1] = ...` 直接修改位置 | 改为 `_executor.recompute_position()` |
| `safety_shield.py::InteractionGuard.guard` | 直接按比例缩放位置 | 改为通过减速 + 运动学重算 |
| `plan_adversarial.py::_final_*` | `self.stats[iid][0/1] = ...` 直接修改位置 | 已注释调用，标记为废弃 |

### 4.2 注释更新情况

所有保留的代码文件中：
- 废弃方法已添加 `[已废弃 - vNext]` 标记
- 新实现添加了设计原则说明
- 关键约定（如 yaw 偏移）有明确注释

---

## 五、与 HUGSIM 的耦合情况

### 5.1 完整耦合链路

```
GUI 插入 NPC
    ↓
point_cloud.js 生成 plan_list YAML
    ↓
run_adversarial.py 加载配置
    ↓
hug_sim_adversarial.py 初始化环境
    ↓ (传递静态障碍物点云)
plan_adversarial.py 初始化 Planner
    ↓ (加载 OptimizedAdversarialController)
plan_traj() 每步调用
    ↓
OptimizedAdversarialController.update()
    ↓
返回 torch.Tensor [a, b, yaw, v]
    ↓
渲染驾驶视频
```

### 5.2 关键接口兼容

| 接口 | 说明 |
|------|------|
| `controller.update(state, dt, ego_state, ego_future, neighbors, timestamp, path, unified_map)` | 完全兼容 HUGSIM 调用契约 |
| 返回值 `torch.Tensor [a, b, yaw, v]` | 与 HUGSIM 状态格式一致 |
| `controller.set_lane_graph(lane_graph)` | 注入车道图 |
| `controller.set_role(role)` | 多车协调角色设置 |

---

## 六、异常情况兜底处理

| 异常情况 | 处理方式 | 代码位置 |
|----------|----------|----------|
| **SplinePlanner 返回空轨迹** | 使用 `constant_headaway` 匀速直行 | `TrajectorySampler._fallback_constant_headaway()` |
| **越出道路边界** | 减速 + 运动学重算位置 | `HardConstraintGuard._correct_boundary()` |
| **NPC 碰撞风险** | 减速避让 | `HardConstraintGuard._correct_npc_collision()` |
| **静态障碍物碰撞** | 大幅减速 | `HardConstraintGuard._correct_static_collision()` |
| **主动接近 Ego** | 减速 + 远离 | `HardConstraintGuard._correct_ego_approach()` |
| **速度过低** | 强制最小速度 2.0 m/s | `HardConstraintGuard.guard()` |
| **位移不连续** | 运动学公式修正 | `plan_adversarial.py` 第948-960行 |
| **无 HD 地图** | 使用 `RoadBoundaryEstimator` | `plan_adversarial.py::_update_boundary_estimator()` |

---

## 七、版本信息

- **版本**: 3.2.1 (v21.0)
- **核心改进**: 采用 SplinePlanner 采样 + 严格运动学执行
- **关键修复**: 消除所有直接位置修改，解决"闪现"问题
- **兼容性**: 完全兼容 HUGSIM 原生接口

### v21.0 更新内容 (2026-01-16)

| 模块 | 改进项 | 描述 |
|------|--------|------|
| `trajectory_sampler.py` | 行为专用代价函数 | SQUEEZE/CUTIN/FOLLOW_CLOSE专用代价计算 |
| `trajectory_sampler.py` | Ego未来位置预测 | CUTIN使用Ego未来位置进行超车规划 |
| `behavior_selector.py` | Ego变道检测 | `_detect_ego_lane_change()` 检测Ego变道意图 |
| `behavior_selector.py` | SQUEEZER变道跟随 | 当Ego变道时，SQUEEZER主动追赶到新位置 |
| `trajectory_evaluator.py` | 横向并行增强 | SQUEEZE行为保持与Ego纵向并行 |

### v22.0 更新内容 (2026-01-16)

| 模块 | 改进项 | 描述 |
|------|--------|------|
| `trajectory_evaluator.py` | NPC碰撞检测 | `_will_collide_with_npcs()` 防止NPC穿模 |
| `trajectory_sampler.py` | CHASE专用代价函数 | 使用Ego未来位置+方向代价 |
| `trajectory_sampler.py` | APPROACH专用代价函数 | 强调方向对准，适合侧方场景 |
| `trajectory_sampler.py` | BLOCK/BRAKE专用代价函数 | 横向跟随代价强化 |
| `behavior_selector.py` | BLOCKER变道跟随 | 检测Ego变道并主动CUTIN跟随 |

---

## 八、使用说明

### 8.1 运行对抗仿真

```bash
cd /home/huakanghui/code/HUGSIM
python -m workdir.adversarial_impl.run_adversarial \
    --scene_path outputs/reconstruction/ltf \
    --plan_path workdir/adversarial_impl/configs/plan_list.json \
    --output outputs/simulation/ltf/adversarial
```

### 8.2 GUI 配置 NPC

1. 在 HUGSIM GUI 中插入 NPC 车辆
2. 选择控制器类型：`AdversarialController` 或 `OptimizedAdversarialController`
3. 设置 `initial_speed` 参数
4. 导出 `plan_list.json` 配置

