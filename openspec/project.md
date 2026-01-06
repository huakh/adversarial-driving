# HUGSIM 项目开发规范

> **HUGSIM**: A Real-Time, Photo-Realistic and Closed-Loop Simulator for Autonomous Driving
> 
> 本文档定义了 HUGSIM 仓库的开发规范、代码约定、运行方式和验收标准。

---

## 1. 项目概述

### 1.1 项目目标

HUGSIM 是一个基于 3D Gaussian Splatting 的实时、高保真、闭环自动驾驶仿真器。核心能力包括：

1. **场景重建**：从真实驾驶数据重建高保真 3DGS 场景
2. **闭环仿真**：支持与 AD 算法（UniAD、VAD、NAVSIM/LTF）实时交互
3. **对抗测试**：生成泛化对抗驾驶行为，暴露 AD 模型缺陷（支持任意位置对抗）
4. **数据资产化**：输出可用于训练的对抗场景数据

### 1.2 技术栈

| 层级 | 技术 |
|-----|------|
| 语言 | Python 3.11 |
| 深度学习 | PyTorch 2.4.1 + CUDA 11.8 |
| 渲染 | gsplat (3D Gaussian Splatting) |
| 仿真环境 | Gymnasium 1.1.1 |
| 依赖管理 | Pixi (conda-forge + PyPI) |
| GUI | Flask + Three.js |
| 配置 | OmegaConf + YAML |

---

## 2. 目录结构

```
HUGSIM/
├── openspec/                 # OpenSpec 规范目录
│   ├── project.md           # 本文档 - 项目规范
│   ├── AGENTS.md            # AI 助手指令
│   ├── specs/               # 已实现的能力规范
│   └── changes/             # 变更提案
│
├── sim/                      # 仿真核心模块
│   ├── hugsim_env/          # Gymnasium 环境封装
│   │   └── envs/
│   │       └── hug_sim.py   # HUGSimEnv 主类
│   └── utils/
│       ├── plan.py          # 车辆控制器调度
│       ├── agent_controller.py  # 内置控制器（IDM, Constant, Attack）
│       ├── sim_utils.py     # 轨迹转换、坐标变换
│       ├── launch_ad.py     # AD 客户端启动
│       └── score_calculator.py  # 评估指标
│
├── gaussian_renderer/        # 3DGS 渲染器
├── scene/                    # 场景与高斯模型管理
├── utils/                    # 通用工具函数
│
├── workdir/                  # 🎯 开发工作目录（对抗行为生成 v6.2+）
│   ├── adversarial_impl/    # 对抗模块实现
│   │   ├── coach.py         # AdversarialCoach 控制器（1459行，8种策略）
│   │   ├── plan_adversarial.py   # 修改后的控制器调度（全局护盾）
│   │   ├── hug_sim_adversarial.py# 修改后的仿真环境
│   │   ├── run_adversarial.py    # 运行入口（Monkey Patch）
│   │   ├── health_check.py       # 健康检查工具
│   │   ├── README.md             # 模块使用文档
│   │   └── gui/                  # 对抗场景配置 GUI
│   │       ├── run_adversarial_gui.py  # GUI 入口
│   │       ├── static/           # 静态资源
│   │       └── templates/        # HTML 模板
│   ├── configs/             # 工作目录配置文件
│   │   ├── adversarial_scenarios/  # 对抗场景配置集
│   │   └── example_adversarial_scenario.yaml  # 示例配置
│   ├── 方案修复版本2.md     # 设计方案 v6.0
│   ├── 方案修复版本3.md     # 设计方案 v6.1
│   ├── 方案修复版本4.md     # 设计方案 v7（任意位置对抗）
│   ├── 版本修复版本5.md     # 设计方案 v5（泛化+类人+全局护盾）
│   └── 新方案_v3_泛化对抗周车_实现方案.md  # 泛化方案
│
├── gui/                      # 原始场景配置 GUI
├── eval_render/              # 评估与导出脚本
├── hugsim_deps/              # 第三方依赖（源码安装）
├── submodules/               # Git 子模块
│
├── configs/                  # 配置文件模板（可能为空，实际配置在 hugsim_assets/）
├── outputs/                  # 仿真输出目录
│
├── train.py                  # 场景训练入口
├── train_ground.py           # 地面模型训练
├── closed_loop.py            # 标准闭环测试入口
├── activate_hugsim.sh        # 环境激活脚本
├── pixi.toml                 # Pixi 依赖定义
└── pixi.lock                 # 依赖锁定文件
```

### 2.1 关键模块说明

| 模块 | 路径 | 职责 |
|-----|------|-----|
| **HUGSimEnv** | `sim/hugsim_env/envs/hug_sim.py` | Gymnasium 环境，管理仿真循环、渲染、碰撞检测 |
| **planner** | `sim/utils/plan.py` | 车辆控制器调度，维护所有 NPC 状态 |
| **AdversarialCoach** | `workdir/adversarial_impl/coach.py` | 对抗控制器 v6.2+（三阶段状态机 + 8种策略 + 泛化接近） |
| **planner (adversarial)** | `workdir/adversarial_impl/plan_adversarial.py` | 对抗版调度器（全局护盾 + 优先级碰撞检查） |
| **GaussianModel** | `scene/gaussian_model.py` | 3DGS 场景表示 |
| **render** | `gaussian_renderer/__init__.py` | 实时渲染 |

### 2.2 对抗模块架构 (v6.2+)

```
AdversarialCoach 核心流程：
┌─────────────────────────────────────────────────────────────────────┐
│  输入: state, ego_state, ego_future, neighbors, path, unified_map  │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│  1. 反应时延 → 获取延迟后的主车状态                                  │
│  2. 交互走廊构建 → _build_interaction_corridor(ego_future)          │
│  3. 拦截点规划 → _plan_rendezvous() 选择最近可达的交互点             │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│  三阶段状态机                                                        │
│  ┌──────────┐   进入走廊    ┌─────────┐   完成/超时   ┌───────────┐ │
│  │ APPROACH │ ───────────→ │ ENGAGE  │ ───────────→ │  FOLLOW   │ │
│  │ 导航接近  │              │ 执行策略 │              │ 正常驾驶   │ │
│  └──────────┘              └─────────┘              └───────────┘ │
│       │                         │                                   │
│       │ 不可达                   │ AUTO战术选择                      │
│       ▼                         ▼                                   │
│  [正常驾驶]              [sudden_brake/cut_in/squeeze/...]          │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│  4. 交互保护 → _apply_interaction_guard()                           │
│  5. 物理约束 → _apply_physics_constraints()                         │
│  6. 日志记录 → step.jsonl / event.jsonl                             │
└─────────────────────────────────────────────────────────────────────┘
```

**策略枚举 (8种)：**

| 策略 | 类型 | 描述 |
|-----|------|------|
| `sudden_brake` | 纵向 | 急刹（测试紧急制动） |
| `gradual_slow` | 纵向 | 持续低速（测试跟车调节） |
| `cut_in` | 横向 | 横向切入（测试横向避让） |
| `squeeze` | 横向 | 横向逼近（测试车道保持） |
| `aggressive_follow` | 纵向 | 小车头时距跟随（测试后方感知） |
| `overtake` | 横向 | 加速超越（测试侧后方感知） |
| `follow_leader` | 纵向 | 跟随施压（降级策略） |
| `normal` | 自动 | AUTO战术选择（根据相对位置自动决策） |

---

## 3. 环境配置与启动

### 3.1 依赖安装（首次）

```bash
# 1. 安装 Pixi
curl -fsSL https://pixi.sh/install.sh | sh

# 2. 两阶段安装
# 2.1 先注释 pixi.toml 中 "# install from source code" 以下的包
pixi install

# 2.2 取消注释，再次安装源码包
pixi install

# 3. 安装 apex（InverseForm 依赖）
pixi run install-apex
```

### 3.2 环境激活

**推荐方式**（已配置环境变量）：

```bash
source activate_hugsim.sh
```

**备选方式**：

```bash
pixi shell
# 或
pixi run python your_script.py
```

### 3.3 CUDA 环境

- 要求：CUDA 11.8
- 环境变量自动由 `activate_hugsim.sh` 配置：
  - `CUDA_HOME=/usr/local/cuda-11.8`
  - `LD_LIBRARY_PATH` 包含 CUDA lib64

---

## 4. 常用命令

### 4.1 场景重建（训练）

```bash
# 设置路径
seq="scene-0167"
input_path="/path/to/data/${seq}"
output_path="/path/to/models/${seq}"

# 1. 训练地面模型
CUDA_VISIBLE_DEVICES=0 python train_ground.py \
    --data_cfg ./configs/nusc.yaml \
    --source_path ${input_path} \
    --model_path ${output_path}

# 2. 训练完整场景
CUDA_VISIBLE_DEVICES=0 python train.py \
    --data_cfg ./configs/nusc.yaml \
    --source_path ${input_path} \
    --model_path ${output_path}
```

### 4.2 场景导出

```bash
python eval_render/export_scene.py \
    --model_path ${output_path} \
    --output_path ${export_path} \
    --iteration 30000
```

### 4.3 资产转换（GUI 预处理）

```bash
# 转换车辆模型为 splat 格式
python eval_render/convert_vehicles.py --vehicle_path ${PATH_3DRealCar}

# 转换场景为 splat 格式
python eval_render/convert_scene.py --model_path ${PATH_Scene}
```

### 4.4 标准闭环测试

```bash
sim_cuda=0
ad_cuda=1

CUDA_VISIBLE_DEVICES=${sim_cuda} python closed_loop.py \
    --scenario_path ./configs/benchmark/nuscenes/scenario.yaml \
    --base_path ./configs/sim/nuscenes_base.yaml \
    --camera_path ./configs/sim/nuscenes_camera.yaml \
    --kinematic_path ./configs/sim/kinematic.yaml \
    --ad uniad \
    --ad_cuda ${ad_cuda}
```

### 4.5 对抗闭环测试 ⭐

```bash
source activate_hugsim.sh

# 运行对抗测试（使用预定义场景）
CUDA_VISIBLE_DEVICES=0 python workdir/adversarial_impl/run_adversarial.py \
    --scenario_path workdir/configs/adversarial_scenarios/adversarial_config.yaml \
    --base_path ./configs/sim/nuscenes_base.yaml \
    --camera_path ./configs/sim/nuscenes_camera.yaml \
    --kinematic_path ./configs/sim/kinematic.yaml \
    --ad ltf \
    --ad_cuda 1

# 使用示例配置
CUDA_VISIBLE_DEVICES=0 python workdir/adversarial_impl/run_adversarial.py \
    --scenario_path workdir/configs/example_adversarial_scenario.yaml \
    --base_path ./configs/sim/nuscenes_base.yaml \
    --camera_path ./configs/sim/nuscenes_camera.yaml \
    --kinematic_path ./configs/sim/kinematic.yaml \
    --ad ltf \
    --ad_cuda 1
```

### 4.6 对抗场景配置 GUI

```bash
source activate_hugsim.sh

# 启动 GUI
python workdir/adversarial_impl/gui/run_adversarial_gui.py \
    --scene assets/scenes/nuscenes/scene-0167 \
    --car_folder assets/3DRealCar_V1/splats \
    --port 5000

# 在浏览器中打开 http://127.0.0.1:5000
```

### 4.7 健康检查

```bash
source activate_hugsim.sh

# 验证对抗模块完整性
python workdir/adversarial_impl/health_check.py
```

---

## 5. 代码风格与提交约定

### 5.1 Python 代码风格

| 规则 | 说明 |
|-----|------|
| 缩进 | 4 空格 |
| 行宽 | 120 字符 |
| 引号 | 优先双引号 `"string"` |
| 类型注解 | 推荐使用 `typing` 模块 |
| 文档字符串 | Google 风格 |
| 导入顺序 | 标准库 → 第三方 → 本地模块，每组间空行 |

### 5.2 命名约定

| 类型 | 约定 | 示例 |
|-----|------|------|
| 模块/文件 | snake_case | `plan_adversarial.py` |
| 类 | PascalCase | `AdversarialCoach` |
| 函数/方法 | snake_case | `_compute_long_lat()` |
| 常量 | UPPER_SNAKE | `LATERAL_STRATEGIES` |
| 私有成员 | 前缀下划线 | `_history_positions` |

### 5.3 文件修改约定

> **核心原则**：不直接修改 HUGSIM 原始文件，通过 Monkey Patch 扩展

| 原始文件 | 修改副本位置 | 说明 |
|---------|------------|------|
| `sim/hugsim_env/envs/hug_sim.py` | `workdir/adversarial_impl/hug_sim_adversarial.py` | 修改后的仿真环境 |
| `sim/utils/plan.py` | `workdir/adversarial_impl/plan_adversarial.py` | 修改后的控制器调度（含全局护盾） |

### 5.4 AdversarialCoach 参数说明 (v6.2+)

| 参数 | 类型 | 默认值 | 描述 |
|-----|------|-------|------|
| `strategy` | str | "sudden_brake" | 对抗策略（8种可选） |
| `intensity` | float | 0.5 | 策略强度 (0-1) |
| `reaction_delay_range` | tuple | (0.25, 0.6) | 反应时延区间（秒） |
| `hold_duration` | float | 1.5 | ENGAGE 阶段持续时间 |
| `max_engage_duration` | float | 8.0 | ENGAGE 最大时长（超时自动退出） |
| `lateral_speed_max` | float | 1.2 | 最大横向速度 (m/s) |
| `k_cutin_far` | float | 0.4 | 远距离切入增益 |
| `k_cutin_near` | float | 0.6 | 近距离切入增益 |
| `k_squeeze` | float | 0.25 | 挤压增益 |
| `lane_width` | float | 3.5 | 车道宽度 (m) |
| `max_acc` | float | 3.0 | 最大加速度 (m/s²) |
| `max_decel` | float | 7.0 | 最大减速度 (m/s²) |
| `max_steer_rate` | float | 0.5 | 最大转向速率 (rad/s) |
| `max_lateral_acc` | float | 4.0 | 最大横向加速度 (m/s²) |
| `safety_min_gap` | float | 4.5 | 安全最小间距 (m) |
| `critical_distance` | float | 2.0 | 临界碰撞距离 (m) |
| `base_speed` | float | 5.0 | 基础速度 (m/s) |
| `max_speed` | float | 15.0 | 最大速度 (m/s) |
| `slot_threshold` | float | 8.0 | 到达槽位的距离阈值 (m) |
| `slot_long_offset` | float | 15.0 | 纵向策略的前方偏移 (m) |
| `replan_interval` | int | 5 | 拦截点重规划步长间隔 |
| `seed` | int | None | 随机种子（用于反应时延采样） |

### 5.5 Git 提交约定

提交信息格式：`<type>(<scope>): <description>`

| Type | 用途 |
|------|------|
| `feat` | 新功能 |
| `fix` | Bug 修复 |
| `refactor` | 重构（不改变行为） |
| `docs` | 文档更新 |
| `test` | 测试相关 |
| `chore` | 构建/工具链 |

示例：

```
feat(adversarial): 添加三阶段状态机
fix(coach): 修复低速场景的 yaw 估计
docs(openspec): 完善项目规范文档
```

### 5.6 分支策略

| 分支 | 用途 |
|-----|------|
| `main` | 稳定版本 |
| `dev` | 开发分支 |
| `feature/<name>` | 功能开发 |
| `fix/<name>` | Bug 修复 |

---

## 6. 实验产物存放规则

### 6.1 输出目录结构

```
outputs/simulation/<ad_method>/<scene>_<mode>/
├── video.mp4                # 仿真视频（6路相机拼接）
├── data.pkl                 # 仿真数据（轨迹、碰撞等）
├── infos.pkl                # 每帧 info 信息
├── eval.json                # 评估结果
├── ground.ply               # 地面点云
├── scene.ply                # 场景点云
├── obs_pipe                 # 通信管道（运行时）
├── plan_pipe                # 通信管道（运行时）
│
├── # === 对抗测试专属 (v6.2+) ===
├── version_info.json        # 版本信息（含v6.2特性标记）
├── adversarial_stats.json   # 对抗控制器统计（含策略调整信息）
├── step.jsonl               # 逐帧日志（含tactic, rendezvous_goal, shield_action）
├── event.jsonl              # 事件日志（含engage_enter/exit, shield_action, unreachable）
└── meta.yaml                # 元信息（含v6.2_features）
```

### 6.2 命名规则

| 产物 | 命名格式 | 示例 |
|-----|---------|------|
| 输出目录 | `<scene>_<mode>` | `scene-0167_adversarial_test` |
| 视频 | `video.mp4` | - |
| 日志 | `step.jsonl`, `event.jsonl` | - |
| 配置快照 | 与场景同名 `.yaml` | `adversarial_config.yaml` |

### 6.3 日志格式 (v6.2+)

**step.jsonl**（每帧一条，v6.2+增强）：

```json
{
  "frame_idx": 100,
  "timestamp": 20.0,
  "agent_id": "agent_0",
  "phase": "engage",
  "tactic": "sudden_brake",
  "strategy": "sudden_brake",
  "slot_error": 2.3,
  "distance_to_ego": 12.5,
  "longitudinal": 8.2,
  "lateral": -0.3,
  "decision_reason": "executing_sudden_brake",
  "constraints": ["acc_limited"],
  "ego_intent": {"intent": "braking", "acc": -2.1, "yaw_rate": 0.01},
  "rendezvous_goal": {"index": 3, "target_a": 12.5, "target_b": 45.2, "eta": 2.1, "dist": 8.5},
  "shield_action": null,
  "engage_success": true,
  "state": {"a": 10.2, "b": 42.1, "yaw": 0.12, "v": 5.5},
  "final_state": {"a": 10.1, "b": 42.3, "yaw": 0.12, "v": 5.2}
}
```

**event.jsonl**（事件触发时，v6.2+增强）：

```json
{
  "event_id": 1,
  "event_type": "engage_enter",
  "timestamp": 5.2,
  "step": 26,
  "agent_id": "agent_0",
  "description": "进入ENGAGE",
  "strategy": "sudden_brake",
  "phase": "engage"
}
```

**新增事件类型 (v6.2+)：**

| 事件类型 | 描述 |
|---------|------|
| `engage_enter` | 进入 ENGAGE 阶段 |
| `engage_exit` | 退出 ENGAGE 阶段 |
| `shield_action` | 全局护盾干预（冻结位置） |
| `unreachable` | 拦截点不可达，退化为正常驾驶 |
| `precondition_failed` | 策略前置条件不满足 |
| `strategy_fallback` | 策略自动降级 |
| `precondition_passed` | 策略前置条件检查通过 |

---

## 7. 对抗行为生成验收标准 ⭐

### 7.1 最小可复现命令

```bash
# 前置条件
source activate_hugsim.sh
cd /home/huakanghui/code/HUGSIM

# 验证 AdversarialCoach 参数传递
python -c "
from workdir.adversarial_impl.coach import AdversarialCoach, Strategy, LATERAL_STRATEGIES
import torch

# 创建控制器
coach = AdversarialCoach(strategy='cut_in', intensity=0.6)

# 验证初始化
assert coach.strategy == Strategy.CUT_IN
assert coach.intensity == 0.6
assert coach.strategy in LATERAL_STRATEGIES

# 测试 update
state = torch.tensor([-3.5, -20.0, 0.0, 7.0])
ego_state = torch.tensor([0.0, 0.0, 0.0, 5.0])
result = coach.update(state=state, dt=0.2, ego_state=ego_state)

print('✓ AdversarialCoach 初始化成功')
print(f'  策略: {coach.strategy.value}')
print(f'  初始阶段: {coach.phase}')
print(f'  输出状态: a={result[0]:.2f}, b={result[1]:.2f}')
"

# 验证三阶段状态机
python -c "
from workdir.adversarial_impl.coach import AdversarialCoach
import torch

coach = AdversarialCoach(strategy='sudden_brake', slot_long_offset=10.0, slot_threshold=3.0)
state = torch.tensor([0.0, -15.0, 0.0, 8.0])  # 后方15m
ego_state = torch.tensor([0.0, 0.0, 0.0, 5.0])

# 模拟多步
for i in range(50):
    result = coach.update(state=result if i > 0 else state, dt=0.2, ego_state=ego_state)
    if i % 10 == 0:
        print(f'Step {i}: phase={coach.phase}, b={result[1]:.1f}m')

print(f'✓ 最终阶段: {coach.phase}')
"
```

### 7.2 验收检查清单 (v6.2+)

| 检查项 | 验证方法 | 通过标准 |
|-------|---------|---------|
| **1. 参数传递** | 创建 AdversarialCoach 后检查属性 | 策略、强度等与配置一致 |
| **2. 状态机启动** | 检查初始 phase | 必须为 `approach` |
| **3. APPROACH 生效** | 查看 step.jsonl 中 slot_error | 逐步减小 |
| **4. ENGAGE 触发** | 查看 event.jsonl | 存在 `engage_enter` 事件 |
| **5. 主车反应** | 观看视频 | 主车有明显减速/避让 |
| **6. FOLLOW 正常** | 观看视频后半段 | 周车无异常行为 |
| **7. 无穿模** | 观看视频 | 车辆无重叠 |
| **8. 日志完整** | 检查输出文件 | step.jsonl, event.jsonl, meta.yaml, version_info.json 存在 |
| **9. 前置条件检查** | 查看 event.jsonl | 横向策略有 `precondition_passed/failed` 事件 |
| **10. 策略调整** | 查看 adversarial_stats.json | `strategy_adjusted` 字段反映是否降级 |
| **11. 交互走廊** | 查看 step.jsonl | `rendezvous_goal` 非空 |
| **12. 护盾动作** | 多车场景查看 event.jsonl | 碰撞时有 `shield_action` 事件 |

### 7.3 输出检查命令

```bash
# 假设输出目录
OUTPUT_DIR="outputs/simulation/ltf/scene-0167_adversarial_test"

# 检查文件完整性
ls -la ${OUTPUT_DIR}/

# 期望输出：
# video.mp4
# adversarial_stats.json
# step.jsonl
# event.jsonl
# meta.yaml
# version_info.json
# data.pkl
# eval.json

# 检查 phase 分布
cat ${OUTPUT_DIR}/step.jsonl | python -c "
import sys, json
from collections import Counter
phases = Counter()
for line in sys.stdin:
    data = json.loads(line)
    phases[data.get('phase', 'unknown')] += 1
print('Phase 分布:', dict(phases))
"

# 检查事件
cat ${OUTPUT_DIR}/event.jsonl | head -10

# 检查版本信息
cat ${OUTPUT_DIR}/version_info.json | python -m json.tool
```

### 7.4 常见问题排查 (v6.2+)

| 问题 | 可能原因 | 解决方案 |
|-----|---------|---------|
| 周车不动 | YAML 中 speed=0 | 设置合理初始速度 |
| 始终在 APPROACH | slot_threshold 过小 或 rendezvous_goal 为空 | 增大 slot_threshold 或检查 ego_future 传递 |
| 直接进入 FOLLOW | 初始位置已在槽位 或 拦截点不可达 | 调整初始位置；查看 `unreachable` 事件 |
| 穿模 | 多车碰撞检查未生效 | 检查 plan_adversarial.py 是否正确 Patch |
| 主车无反应 | AD 算法未正确连接 | 检查 AD 客户端日志 |
| 横向策略不工作 | 在主车道但选了横向策略 | 查看 `strategy_fallback` 事件，自动降级到纵向策略 |
| 夹车/阻塞异常 | 正常驾驶不合理 | 检查 `_normal_drive` 中 IDM 跟车逻辑 |
| 护盾频繁触发 | 多车距离过近 | 调整初始位置或降低 `safety_min_gap` |
| tactic 与配置不符 | AUTO 战术选择启用 | 当 strategy=normal 时会自动选择 tactic |

---

## 8. 外部依赖

### 8.1 AD 客户端

| 客户端 | 仓库 | 说明 |
|-------|------|------|
| UniAD | [UniAD_SIM](https://github.com/hyzhou404/UniAD_SIM) | 需单独环境 |
| VAD | [VAD_SIM](https://github.com/hyzhou404/VAD_SIM) | 需单独环境 |
| NAVSIM/LTF | [NAVSIM](https://github.com/hyzhou404/NAVSIM) | 可共用 HUGSIM 环境 |

### 8.2 数据资产

| 资产 | 来源 | 说明 |
|-----|------|------|
| 场景 | HuggingFace HUGSIM | 预训练的 3DGS 场景 |
| 车辆 | 3DRealCar | Gaussian Splatting 车辆模型 |
| 地图 | NuScenes/Waymo | HD Map |

### 8.3 配置文件

配置文件通常位于 `hugsim_assets/configs/` 或场景目录中：

| 配置 | 路径模式 | 说明 |
|-----|---------|------|
| base | `configs/sim/<dataset>_base.yaml` | AD 客户端路径、模型路径 |
| camera | `configs/sim/<dataset>_camera.yaml` | 相机内外参 |
| kinematic | `configs/sim/kinematic.yaml` | 运动学参数（dt 等） |
| scenario | `configs/benchmark/<dataset>/<name>.yaml` | 场景定义（plan_list） |

---

## 9. 重要约束

### 9.1 技术约束

- **GPU 要求**：至少 1 张支持 CUDA 11.8 的 GPU
- **内存要求**：建议 ≥32GB RAM
- **Python 版本**：必须使用 3.11（Pixi 管理）
- **实时性**：仿真需要 ≥4 FPS 以保证 AD 算法正常运行

### 9.2 开发约束

- **不直接修改 HUGSIM 原始代码**：使用 Monkey Patch,在workdir文件夹下修改
- **保持向后兼容**：新增参数必须有默认值
- **先测试后合并**：通过验收检查清单

### 9.3 法规约束

- 使用 NuScenes/Waymo 数据需遵循其许可协议
- 仿真结果不可用于实车部署

---

## 10. 参考资料

- [HUGSIM 论文](https://arxiv.org/abs/2412.01718)
- [项目主页](https://xdimlab.github.io/HUGSIM/)
- [对抗行为方案 v6.0](workdir/方案修复版本2.md)
- [对抗行为方案 v6.1](workdir/方案修复版本3.md)
- [对抗行为方案 v7](workdir/方案修复版本4.md)
- [泛化对抗方案 v5](workdir/版本修复版本5.md)
- [刘震博士论文](workdir/面向自动驾驶测试的对抗驾驶行为生成方法研究_刘震.pdf)

---

## 11. 版本历史

| 版本 | 日期 | 主要变更 |
|-----|------|---------|
| v6.0 | 2025-12-24 | 三阶段状态机、6种策略、全局碰撞检查 |
| v6.2 | 2025-12-25 | 前置条件检查、智能兜底、squeeze泛化、增强日志 |
| v6.3 | 2025-12-25 | 交互走廊、拦截点规划、AUTO战术选择、轻量IDM正常驾驶 |

**v6.2+ 核心特性：**

1. **前置条件检查**：横向策略（cut_in, squeeze, overtake）自动检查是否在邻道
2. **智能兜底**：配置错误时自动降级到纵向策略（sudden_brake 或 aggressive_follow）
3. **Squeeze 泛化**：支持从任意位置工作，目标是压到分界线附近（0.6倍车道宽度）
4. **交互走廊**：基于 `ego_future` 构建主车未来轨迹走廊，任意位置周车可导航接近
5. **拦截点规划**：`_plan_rendezvous()` 选择最近可达的交互点
6. **AUTO 战术选择**：当 `strategy=normal` 时，根据相对纵/横向位置自动选择最佳策略
7. **全局护盾**：`_resolve_collisions()` 统一仲裁所有车辆，防止周车-周车穿模
8. **轻量 IDM 正常驾驶**：`_normal_drive()` 使用 IDM 跟车 + 车道跟随

---

*最后更新：2025-12-25 | HUGSIM v6.2+*
