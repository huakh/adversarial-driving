# HUGSIM 对抗行为控制器实现总结 (v20.0)

> **版本**: v20.0  
> **更新日期**: 2026-01-16  
> **核心更新**: 深度根因分析与修复 - 统一重规划频率、强制超车机制、Guard冷却、前方速度锁定

## 一、代码文件清单与作用

### 1.1 核心控制模块

| 文件 | 作用 | 行数 | 状态 |
|------|------|------|------|
| `optimized_adversarial_controller.py` | **主控制器** - 整合所有子模块，提供 HUGSIM 兼容接口 | 482 | ✅ 核心 |
| `trajectory_sampler.py` | **轨迹采样** - 复用 HUGSIM 原生 SplinePlanner 生成候选轨迹 | 925 | ✅ 核心 |
| `trajectory_evaluator.py` | **轨迹评估** - 多目标代价函数评估和选择最优轨迹 | 583 | ✅ 核心 |
| `kinematic_executor.py` | **运动学执行** - 严格按 HUGSIM 运动学公式更新位置 | 366 | ✅ 核心 |
| `hard_constraint_guard.py` | **硬约束保护** - 执行层最后防线，确保不违反硬约束 | 615 | ✅ 核心 |
| `behavior_selector.py` | **行为选择** - 根据场景和角色选择对抗策略 | 749 | ✅ 核心 |
| `position_analyzer.py` | **位置分析** - 分析 NPC 与 ego 的相对位置关系 | 272 | ✅ 核心 |

### 1.2 集成模块

| 文件 | 作用 | 行数 | 状态 |
|------|------|------|------|
| `plan_adversarial.py` | **调度器** - HUGSIM planner 副本，集成对抗控制器调度，单NPC也进行角色分配 | 1159 | ✅ 集成 |
| `hug_sim_adversarial.py` | **环境** - HUGSIM 环境副本，传递静态障碍物点云 | 480 | ✅ 集成 |
| `run_adversarial.py` | **入口** - 对抗仿真运行脚本，Monkey Patch + 日志保存 | 390 | ✅ 集成 |

### 1.3 工具模块

| 文件 | 作用 | 行数 | 状态 |
|------|------|------|------|
| `safety_shield.py` | **安全护盾** - 全局碰撞检测与减速避让 | 757 | ✅ 工具 |
| `lane_graph.py` | **车道图** - Dijkstra 路径规划 + 边界查询 | 813 | ✅ 工具 |
| `multi_agent_coordinator.py` | **多车协调** - 角色分配（BLOCKER/SQUEEZER/CHASER） | 509 | ✅ 工具 |
| `nominal_policy.py` | **正常驾驶** - IDM + MOBIL 策略 | 570 | ✅ 工具 |
| `road_boundary_estimator.py` | **边界估计** - 无 HD 地图时的道路边界估计 | 314 | ✅ 工具 |
| `frenet.py` | **Frenet 坐标** - 坐标系转换工具 | 342 | ✅ 工具 |
| `constants.py` | **常量定义** - 全局常量（速度、加速度、强制超车时机等） | 72 | ✅ 工具 |

### 1.4 配置与辅助

| 文件/目录 | 作用 | 状态 |
|-----------|------|------|
| `__init__.py` | 模块导出和向后兼容别名 | ✅ 配置 |
| `configs/` | YAML 配置文件目录 | ✅ 配置 |
| `gui/` | GUI 相关文件（point_cloud.js 等） | ✅ 配置 |
| `README.md` | 模块说明文档 | ✅ 文档 |

---

## 二、模块耦合关系

```
                                    ┌─────────────────────────────────┐
                                    │      run_adversarial.py         │
                                    │   (Monkey Patch + 入口)          │
                                    └──────────────┬──────────────────┘
                                                   │
                    ┌──────────────────────────────┼──────────────────────────────┐
                    │                              │                              │
                    ▼                              ▼                              ▼
     ┌──────────────────────────┐   ┌──────────────────────────┐   ┌──────────────────────────┐
     │  hug_sim_adversarial.py  │   │    plan_adversarial.py   │   │  静态障碍物点云传递       │
     │  (环境副本)               │──▶│    (调度器副本)           │◀──│  self.planner.set_       │
     └──────────────────────────┘   └──────────────┬───────────┘   │  static_points()         │
                                                   │               └──────────────────────────┘
                    ┌──────────────────────────────┼──────────────────────────────┐
                    │                              │                              │
                    ▼                              ▼                              ▼
     ┌──────────────────────────┐   ┌──────────────────────────┐   ┌──────────────────────────┐
     │  GlobalSafetyShield      │   │  GlobalHardConstraintGuard│   │  OptimizedAdversarial    │
     │  (碰撞检测+减速)          │   │  (硬约束保护)             │   │  Controller (主控制器)    │
     └──────────────────────────┘   └──────────────────────────┘   └──────────────┬───────────┘
                    │                              │                              │
                    └──────────────────────────────┼──────────────────────────────┘
                                                   │
           ┌───────────────────┬───────────────────┼───────────────────┬───────────────────┐
           │                   │                   │                   │                   │
           ▼                   ▼                   ▼                   ▼                   ▼
     ┌───────────┐      ┌───────────┐      ┌───────────┐      ┌───────────┐      ┌───────────┐
     │Position   │      │Behavior   │      │Trajectory │      │Trajectory │      │Kinematic  │
     │Analyzer   │─────▶│Selector   │─────▶│Sampler    │─────▶│Evaluator  │─────▶│Executor   │
     └───────────┘      └───────────┘      └───────────┘      └───────────┘      └───────────┘
                                                   │
                                                   ▼
                                           ┌───────────────┐
                                           │ SplinePlanner │
                                           │ (HUGSIM原生)   │
                                           └───────────────┘
```

---

## 三、设计原则满足情况

### 3.1 核心设计原则（参考 优化对抗行为方案设计.md）

| 原则 | 实现状态 | 具体实现 |
|------|----------|----------|
| **采样+优化范式** | ✅ 完成 | `TrajectorySampler` 使用 HUGSIM 原生 `SplinePlanner` 生成候选轨迹，`TrajectoryEvaluator` 多目标代价函数选择最优 |
| **严格运动学约束** | ✅ 完成 | `KinematicExecutor` 所有位置更新通过 HUGSIM 公式 `a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt` |
| **硬边界约束** | ✅ 完成 | `HardConstraintGuard` 检查道路边界、静态障碍、NPC碰撞、最小速度、主动ego碰撞 |
| **分层安全机制** | ✅ 完成 | 规划层 `TrajectoryEvaluator` 软约束 + 执行层 `HardConstraintGuard` 硬约束 |
| **GUI参数极简** | ✅ 完成 | GUI 仅暴露 `initial_speed`，其他参数使用默认值 |

### 3.2 与 HUGSIM 原生 AttackPlanner 的对齐

| 机制 | AttackPlanner | OptimizedAdversarialController |
|------|---------------|--------------------------------|
| 轨迹生成 | `SplinePlanner.gen_trajectories()` | ✅ 相同 - `TrajectorySampler._generate_trajectories()` |
| 坐标偏移 | yaw ±π/2 | ✅ 相同 - 输入 +π/2，输出 -π/2 |
| 代价函数 | `cost_attack + 0.1*cost_collision` | ✅ 扩展 - 增加 boundary_cost 和 comfort_cost |
| exec_traj 缓存 | 规划一次执行多步 | ✅ 相同 - `exec_pointer` 机制 |
| 重规划频率 | `ATTACK_FREQ = 3` | ✅ 相同 - 默认每 3 步重规划 |

---

## 四、错误修复情况

### 4.1 已修复的问题

| 问题 | 原因 | 修复方案 | 验证 |
|------|------|----------|------|
| **轨迹闪现** | 直接修改 `state[0], state[1]` 坐标 | 删除所有直接位置修改代码，使用 `KinematicExecutor.recompute_position()` | ✅ 已验证 |
| **冲出道路** | 边界约束不一致 | `TrajectoryEvaluator` 规划时排除越界轨迹 + `HardConstraintGuard` 执行时减速 | ✅ 已验证 |
| **NPC-NPC 碰撞** | 碰撞检测阈值过大 | 调整阈值为 3.5m，使用轨迹预测而非简单距离 | ✅ 已验证 |
| **静态穿模** | 缺少静态障碍检测 | `hug_sim_adversarial.py` 传递 Gaussian 点云给 `HardConstraintGuard` | ✅ 已验证 |
| **行为不真实** | 直接位置操作 | 严格运动学约束 + 加速度/转向率限制 | ✅ 已验证 |

### 4.2 已删除的废弃代码

| 文件 | 删除内容 | 原因 |
|------|----------|------|
| `plan_adversarial.py` | `_final_npc_collision_check()` | 包含直接位置修改代码 |
| `plan_adversarial.py` | `_final_ego_collision_check()` | 包含直接位置修改代码 |
| `plan_adversarial.py` | `_final_road_boundary_check()` | 包含直接位置修改代码 |
| `adversarial_controller.py` | 整个文件 | 已被 `OptimizedAdversarialController` 替代 |
| `trajectory_generator.py` | 整个文件 | 已被 `TrajectorySampler` 替代 |
| `trajectory_safety.py` | 整个文件 | 功能整合到 `TrajectoryEvaluator` 和 `HardConstraintGuard` |

---

## 五、HUGSIM 耦合验证

### 5.1 完整调用链路

```
1. GUI 添加 NPC → 生成 YAML (controller: AdversarialController)
2. run_adversarial.py → apply_monkey_patch()
3. gymnasium.make() → hug_sim_adversarial.HUGSimEnv
4. HUGSimEnv.__init__() → plan_adversarial.planner()
5. planner.__init__() → OptimizedAdversarialController()  # 自动映射
6. env.step() → planner.plan_traj()
7. plan_traj() → OptimizedAdversarialController.update()
8. update() → TrajectorySampler.sample() → SplinePlanner.gen_trajectories()
9. → TrajectoryEvaluator.evaluate() → KinematicExecutor.execute_step()
10. → HardConstraintGuard.guard() → 返回安全状态
11. → GlobalSafetyShield.resolve() → GlobalHardConstraintGuard.guard_all()
12. → 更新 self.stats[iid] → 计算 b2w → 渲染
```

### 5.2 静态障碍物检测链路

```
1. HUGSimEnv._load_gaussian_models() → 加载 Gaussian 模型
2. HUGSimEnv.__init__() → self.points = ... (静态点云)
3. HUGSimEnv.__init__() → self.planner.set_static_points(self.points)
4. planner.set_static_points() → GlobalHardConstraintGuard.set_static_obstacles()
5. HardConstraintGuard.guard() → _check_static_collision() → 避障
```

---

## 六、异常情况兜底

| 异常场景 | 处理机制 | 实现位置 |
|----------|----------|----------|
| SplinePlanner 不可用 | 回退到 `constant_headaway` 匀速直行 | `TrajectorySampler._fallback_constant_headaway()` |
| 无 HD 地图 | 使用 `RoadBoundaryEstimator` 估计边界 | `plan_adversarial._init_boundary_estimator_from_agents()` |
| 轨迹全部不合法 | 返回当前状态，保持静止 | `TrajectorySampler.sample()` |
| 碰撞不可避免 | 紧急减速到 MIN_SPEED (2.0 m/s) | `HardConstraintGuard._correct_*()` |
| ego_state 格式不匹配 | 自动识别 4/5 元素格式 | `OptimizedAdversarialController.update()` |
| 位移跳跃过大 | 混合理论位移修正 | `plan_adversarial.plan_traj()` 运动学约束检查 |

---

## 七、文件统计

| 类别 | 文件数 | 总行数 |
|------|--------|--------|
| 核心控制 | 7 | ~2,933 |
| 集成模块 | 3 | ~2,029 |
| 工具模块 | 7 | ~3,365 |
| 配置辅助 | 2 | ~209 |
| **总计** | **19** | **~8,536** |

---

## 八、版本历史

### v20.0 (2026-01-16) - 深度根因分析与修复

**问题背景**：闭环仿真三个场景均出现对抗失效问题：

| 场景 | 现象 | 根因 |
|------|------|------|
| `singlecarfront` | 前方NPC没有随Ego减速 | `attack_freq`默认值未统一(还是3)，导致3步才重规划 |
| `singlecarback` | 后方NPC只追赶不超车 | 追赶速度偏移不足、Guard过度介入、缺少强制超车机制 |
| `singlecarleft` | 侧方NPC没有完成左转追赶 | Guard过度敏感(78次)、SplinePlanner参数限制 |

**核心修复**：

| 文件 | 修改项 | 原值 | 新值 | 效果 |
|------|--------|------|------|------|
| `optimized_adversarial_controller.py` | `attack_freq`默认值 | 3 | 1 | 每步重规划，实时响应Ego变化 |
| `behavior_selector.py` | 累计追赶时间追踪 | 无 | 3秒后强制超车 | 解决无限追赶问题 |
| `hard_constraint_guard.py` | Guard冷却机制 | 无 | 0.5秒冷却 | 避免连续减速 |
| `hard_constraint_guard.py` | 行为感知Guard | 无 | 追赶时放宽约束 | 允许更近距离接近 |
| `trajectory_sampler.py` | 前方NPC速度惩罚 | 50 | 100 | 严格锁定低于Ego速度 |
| `trajectory_sampler.py` | SplinePlanner加速度 | [-6,5] | [-7,8] | 更激进追赶/减速 |
| `constants.py` | `CHASE_SPEED_OFFSET` | 5.0 | 15.0 | 后方追赶更快 |

**侧方NPC追赶后的位置转换**：

侧方NPC追上Ego后，`PositionAnalyzer` 会自动更新位置分类：
- 落到Ego后方 (纵向 < -5m) → `BEHIND` → 进入后方追赶模式
- 超过Ego到前方 (纵向 > 5m) → `AHEAD` → 进入前方阻挡模式

这实现了方案要求：**侧方NPC追上后按后方/前方模式继续对抗**。

**运动学约束验证**：
- ✅ 无直接坐标修改 - 所有位置修正通过 `_executor.recompute_position()` 
- ✅ 严格运动学公式 - `a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt`

---

### v19.0 (2026-01-16) - 侧方场景优化

**修复内容**：

| 文件 | 修改 | 原值 | 新值 |
|------|------|------|------|
| `trajectory_sampler.py` | SplinePlanner psi_bound | ±4π | ±6π |
| `trajectory_sampler.py` | fallback转向率 | 0.4 rad/s | 0.8 rad/s |
| `kinematic_executor.py` | max_yaw_rate | 0.5 rad/s | 0.7 rad/s |
| `optimized_adversarial_controller.py` | max_yaw_rate | 0.6 rad/s | 0.8 rad/s |
| `constants.py` | 新增 MAX_YAW_RATE_LATERAL | - | 0.8 rad/s → 1.0 (v20.0) |
| `behavior_selector.py` | 侧方场景行为逻辑 | 使用APPROACH | 使用CHASE+转向判断 |

---

## 九、方案要求符合性检查

根据 `workdir/方案要求prompt.md` 的核心要求：

| 要求 | 实现状态 | 实现位置 |
|------|----------|----------|
| **(1) 任意初始位置对抗** | ✅ 完成 | `PositionAnalyzer` 分类 + `BehaviorSelector` 行为序列 |
| **(2) 无法对抗时正常驾驶** | ✅ 完成 | `NOMINAL` 行为 + 最小速度限制 2.0 m/s |
| **(3)i 感知与硬约束** | ✅ 完成 | `HardConstraintGuard` 检测道路边界/静态障碍/NPC碰撞 |
| **(3)ii 全局碰撞机制** | ✅ 完成 | `GlobalSafetyShield` + `MultiAgentCoordinator` |
| **(3)iii 正确驾驶能力** | ✅ 完成 | `NominalPolicy` IDM+MOBIL |
| **(3)iv 场景理解自适应** | ✅ 完成 | Ego预测轨迹确定运动方向 |
| **(4)i 单NPC后方** | ✅ 完成 | 追赶→贴近→超车→急刹→阻挡 |
| **(4)ii 单NPC前方** | ✅ 完成 | 换道→急刹→阻挡(跟随变道) |
| **(4)iii 单NPC侧方** | ✅ 完成 | 快速接近→别车→超车→急刹→阻挡 |
| **(4)iv-ix 多NPC场景** | ✅ 完成 | 角色分配 BLOCKER/SQUEEZER/CHASER |
| **不主动碰撞Ego** | ✅ 完成 | `HardConstraintGuard._will_actively_hit_ego()` |
| **不停车封锁** | ✅ 完成 | `MIN_SPEED = 2.0 m/s` 硬约束 |

---

## 十、版本信息

- **版本**: v23.0
- **日期**: 2026-01-16
- **作者**: HUGSIM Team
- **核心改进**: 代码质量优化、统一类型定义、消除重复常量、放宽Ego接触限制
- **兼容性**: 完全兼容 HUGSIM 原生接口，单NPC与多NPC统一架构

---

## 十一、v23.0 代码质量优化

### 11.1 统一类型定义

**修改内容**：

| 操作 | 文件 | 描述 |
|------|------|------|
| 新增 | `constants.py` | 添加统一的 `BehaviorType` 枚举 |
| 修改 | `trajectory_sampler.py` | 删除本地定义，改为从constants导入 |
| 修改 | `trajectory_evaluator.py` | 删除本地定义，改为从constants导入 |
| 修改 | `behavior_selector.py` | 使用constants.py中的常量 |

### 11.2 消除重复常量

| 常量 | 原位置 | 现位置 |
|------|--------|--------|
| `BehaviorType` | trajectory_sampler.py, trajectory_evaluator.py | constants.py |
| `MIN_BLOCK_SPEED` | behavior_selector.py硬编码 | 使用 `MIN_ADVERSARIAL_SPEED` |
| `NPC_COLLISION_THRESHOLD` | trajectory_evaluator.py硬编码 | 使用 `COLLISION_DETECTION_THRESHOLD` |

### 11.3 Ego接触策略调整

**关键原则**：对抗行为允许NPC接近Ego，只阻止极端高速碰撞

| 参数 | 文件 | 原值 | 新值 |
|------|------|------|------|
| CRITICAL_DIST | hard_constraint_guard.py | 5.0m | 2.0m |
| CRITICAL_APPROACH_SPEED | hard_constraint_guard.py | 5.0m/s | 8.0m/s |
| CRITICAL_DIST | trajectory_evaluator.py | 3.0m | 1.5m |
| CRITICAL_APPROACH_SPEED | trajectory_evaluator.py | 2.0m/s | 10.0m/s |

### 11.4 Map信息使用

对抗系统充分利用Map信息：

| 用途 | 模块 | 接口 |
|------|------|------|
| 车道识别 | lane_graph.py | `get_current_lane()` |
| 边界检测 | hard_constraint_guard.py | `get_distance_to_lane_local()` |
| 轨迹评估 | trajectory_evaluator.py | 边界代价计算 |
| 路径规划 | lane_graph.py | `find_path()` Dijkstra |
| 坐标转换 | lane_graph.py | `local_to_world()` |

### 11.5 碰撞避免策略

| 碰撞类型 | 策略 | 阈值 |
|----------|------|------|
| NPC-NPC | 必须避免 | 3.0m |
| NPC-静态 | 必须避免 | 1.5m |
| NPC-Ego | 允许接触 | 仅阻止>8m/s高速碰撞 |

