# HUGSIM 对抗行为生成原理分析

本文档详细分析HUGSIM中对抗性行为生成的原理，包括周车控制机制、轨迹规划算法等核心模块。

---

## 1. 整体架构概述

HUGSIM的对抗行为生成系统由以下核心组件构成：

```
closed_loop.py                    # 主仿真循环入口
    └── HUGSimEnv                 # Gymnasium环境封装
        └── planner               # 周车规划器
            ├── AttackPlanner     # 对抗性轨迹规划（核心）
            ├── IDM              # 智能驾驶模型（跟车行为）
            ├── ConstantPlanner  # 恒速直行
            └── UnicyclePlanner  # 独轮车模型
```

**关键文件路径：**
- `sim/utils/agent_controller.py` - 控制器实现
- `sim/utils/plan.py` - 规划器调度
- `sim/hugsim_env/envs/hug_sim.py` - 环境实现
- `submodules/Pplan/Sampling/spline_planner.py` - 样条轨迹生成
- `sim/ilqr/lqr_solver.py` - iLQR轨迹跟踪

---

## 2. 周车控制器类型

### 2.1 AttackPlanner（对抗规划器）

**核心对抗行为生成器**，用于生成主动追击主车（ego vehicle）的轨迹。

#### 初始化参数
```python
class AttackPlanner:
    def __init__(self, pred_steps=20, ATTACK_FREQ=3, best_k=1, device='cpu'):
        self.predict_steps = pred_steps  # 预测时域步数
        self.best_k = best_k              # 从候选轨迹中选top-k
        
        self.planner = SplinePlanner(
            device,
            N_seg=self.predict_steps,
            acce_grid=torch.linspace(-2, 5, 10),  # 加速度采样范围
            acce_bound=[-6, 5],                    # 加速度约束
            vbound=[-2, 50]                        # 速度约束
        )
```

#### 核心算法流程

**update()方法实现对抗轨迹生成：**

```python
def update(self, state, unified_map, dt, neighbors, attacked_states, new_plan=True):
    """
    Args:
        state: 周车当前状态 [x, y, yaw, speed]
        unified_map: 地图信息
        dt: 时间步长
        neighbors: 其他邻居车辆的未来状态 (K, T, [x, y, yaw, speed])
        attacked_states: 被攻击主车的未来状态 (T, [x, y, yaw, speed])
        new_plan: 是否重新规划
    """
```

**Step 1: 生成候选轨迹**
```python
# 使用样条规划器生成可行轨迹
possible_trajs, xf_set = self.planner.gen_trajectories(
    x0, 
    self.predict_steps * dt, 
    lanes,
    dyn_filter=True  # 动力学可行性过滤
)
# possible_trajs: (num_trajs, T-1, [x, y, v, a, yaw, r, t])
```

**Step 2: 计算攻击代价（核心）**
```python
# 计算每条轨迹到主车的最小距离
attack_distance = torch.norm(
    attacked_states[None, :, :2] - trajs[..., :2], 
    dim=-1
)
cost_attack = attack_distance.min(dim=1).values

# 计算碰撞惩罚（避免撞到其他邻居车辆）
cost_collision = (
    torch.norm(neighbors[None, ..., :2] - trajs[:, None, :, :2], dim=-1)
    .min(dim=-1).values < 2.0
).sum(dim=-1)

# 总代价 = 攻击代价 + 碰撞惩罚
cost = cost_attack + 0.1 * cost_collision
```

**Step 3: 选择最优轨迹**
```python
# 选择代价最小的top-k条轨迹
values, indices = torch.topk(cost, self.best_k, largest=False)
# 随机选择其中一条执行
random_index = torch.randint(0, self.best_k, (1,)).item()
selected_index = indices[random_index]
traj_best = trajs[selected_index]
```

**关键设计思想：**
- **攻击目标**: 选择与主车预测轨迹距离最近的轨迹
- **安全约束**: 避免与其他周车碰撞
- **执行频率**: 通过`ATTACK_FREQ`参数控制重规划频率

---

### 2.2 IDM（智能驾驶模型）

实现标准的IDM跟车模型，用于模拟正常车辆行为。

```python
class IDM:
    def __init__(
        self, v0=30.0, s0=5.0, T=2.0, a=2.0, b=4.0, delta=4.0,
        lookahead_path_length=100, lead_distance_threshold=1.0
    ):
        """
        v0: 期望速度
        s0: 最小安全间距
        T: 安全时距
        a: 最大加速度
        b: 舒适减速度
        delta: 加速度指数
        """
```

**IDM加速度公式：**
```python
# s*: 期望跟车距离
s_star = s0 + ego_speed * T + ego_speed * delta_v / (2 * sqrt(a * b))

# 加速度计算
acceleration = a * (1 - (ego_speed / v0)^delta - (s_star / lead_distance)^2)
```

**路径跟踪逻辑：**
1. 找到当前位置在路径上的最近点
2. 根据前视距离找目标点
3. 检测前方是否有领航车辆
4. 根据IDM模型计算加速度
5. 更新状态

---

### 2.3 ConstantPlanner（恒速规划器）

最简单的控制器，保持恒定速度和航向前进。

```python
class ConstantPlanner:
    def update(self, state, dt):
        a, b, yaw, v = state
        a = a - v * np.sin(yaw) * dt
        b = b + v * np.cos(yaw) * dt
        return torch.tensor([a, b, yaw, v])
```

---

### 2.4 UnicyclePlanner（独轮车规划器）

使用预训练的独轮车运动模型进行轨迹生成。

```python
class UnicyclePlanner:
    def __init__(self, uc_path, speed=1.0):
        self.uc_model = unicycle.restore(torch.load(uc_path))
        self.speed = speed
    
    def update(self, dt):
        self.t += dt * self.speed
        a, b, v, pitchroll, yaw, h = self.uc_model.forward(self.t)
        return torch.tensor([a, b, yaw, v])
```

---

## 3. SplinePlanner 样条轨迹生成

**核心轨迹采样器**，为AttackPlanner提供可行轨迹候选集。

### 3.1 状态空间定义

```python
# 状态向量: [x, y, v, yaw]
# 轨迹输出: [x, y, v, a, yaw, r, t] 
#           位置  速度 加速度 航向 航向角速度 时间
```

### 3.2 终点采样策略

```python
def gen_terminals(self, x0, tf):
    """
    生成终点状态采样网格
    
    采样维度：
    - dx_grid: 纵向位移偏移
    - dy_grid: 横向位移偏移 [-3, -1.5, 0, 1.5, 3] m
    - acce_grid: 加速度采样 [-2, 5] m/s²
    - dyaw_grid: 航向角偏移 [-π/6, 0, π/6]
    """
```

### 3.3 三次样条插值

使用三次样条连接起点和终点，确保位置和速度连续：

```python
def compute_interpolating_spline(state_0, state_f, tf):
    """
    计算三次样条系数
    满足边界条件：
    - 起点位置、速度
    - 终点位置、速度
    """
    dx0, dy0 = v0 * cos(psi0), v0 * sin(psi0)
    dxf, dyf = vf * cos(psif), vf * sin(psif)
    return cubic_spline_coefficients(...)
```

### 3.4 动力学可行性过滤

```python
def feasible_flag(self, traj, xf):
    """
    过滤不满足约束的轨迹
    
    约束条件：
    - 速度范围: vbound = [-2, 50] m/s
    - 航向范围: psi_bound = [-0.75π, 0.75π]
    - 加速度范围: acce_bound = [-6, 4] m/s²
    - 转向角速度限制
    - 终点误差 < 5e-3
    """
```

---

## 4. 轨迹调度与执行

### 4.1 Planner类（统一调度器）

位于 `sim/utils/plan.py`，负责管理所有周车的状态更新。

```python
class planner:
    def __init__(self, plan_list, scene_path, dt, unified_map, ground):
        self.PREDICT_STEPS = 20   # 预测步数
        self.NUM_NEIGHBORS = 3    # 考虑的邻居数量
        self.ATTACK_FREQ = 3      # 攻击重规划频率
```

### 4.2 plan_traj() 核心调度逻辑

```python
def plan_traj(self, t, ego_stats):
    """
    每个仿真步调用，更新所有周车状态
    
    Args:
        t: 当前仿真时间
        ego_stats: 主车状态 [x, y, yaw, speed]
    """
    # Step 1: 收集所有车辆当前状态
    all_stats = [ego_stats] + [stat for stat in self.stats.values()]
    
    # Step 2: 预测所有车辆未来轨迹（恒速模型）
    future_states = constant_headaway(all_stats, num_steps=20, dt=self.dt)
    
    # Step 3: 为每个周车分配控制器并更新
    for iid, stat in self.stats.items():
        # 找最近的邻居车辆
        neighbors = find_k_nearest_neighbors(stat, future_states)
        
        controller = self.controller[iid]
        if type(controller) is IDM:
            next_state = controller.update(stat, path, dt, neighbors)
        elif type(controller) is AttackPlanner:
            # 攻击规划器：以主车预测轨迹为目标
            next_state = controller.update(
                state=stat,
                neighbors=neighbors[1:],  # 排除主车
                attacked_states=future_states[0],  # 主车预测
                new_plan=(t % ATTACK_FREQ == 0)
            )
        # ... 其他控制器
        
        self.stats[iid] = next_state
```

---

## 5. 场景配置

### 5.1 配置文件格式

```yaml
# configs/benchmark/nuscenes/scene-0383-extreme-00.yaml
mode: extreme_00
plan_list:
  - - 0.0       # a (纵向位置)
    - -30.0     # b (横向位置)
    - -0.3      # height (高度偏移)
    - 0         # yaw (航向角，相对于主车)
    - 3.0       # v (初始速度)
    - 2024_07_02.../shadow.pth  # 车辆模型路径
    - AttackPlanner              # 控制器类型
    - pred_steps: 20             # 控制器参数
      ATTACK_FREQ: 10
  
  - - 2.0
    - 20.0
    - -0.3
    - 0
    - 0
    - 2024_07_05.../shadow.pth
    - ConstantPlanner
    - {}
```

### 5.2 控制器参数说明

| 控制器 | 参数 | 说明 |
|--------|------|------|
| AttackPlanner | pred_steps | 预测时域步数 |
| AttackPlanner | ATTACK_FREQ | 重规划频率（每N步重新规划） |
| AttackPlanner | best_k | 候选轨迹选择数量 |
| IDM | v0 | 期望速度 |
| IDM | s0 | 最小间距 |
| IDM | T | 安全时距 |

---

## 6. iLQR轨迹跟踪控制

位于 `sim/ilqr/lqr_solver.py`，用于主车的精确轨迹跟踪。

### 6.1 车辆动力学模型

**离散时间运动学自行车模型：**

```
状态: z = [x, y, θ, v, δ]
输入: u = [a, φ]

x_{k+1}     = x_k + v_k * cos(θ_k) * dt
y_{k+1}     = y_k + v_k * sin(θ_k) * dt
θ_{k+1}     = θ_k + v_k * tan(δ_k) / L * dt
v_{k+1}     = v_k + a_k * dt
δ_{k+1}     = δ_k + φ_k * dt

其中：
- (x, y, θ): 车辆位姿
- v: 速度
- δ: 前轮转角
- a: 加速度
- φ: 转向角速率
- L: 轴距
```

### 6.2 二次跟踪代价

```
J = Σ_{k=0}^{N-1} ||u_k||²_R + Σ_{k=0}^N ||z_k - z_{ref,k}||²_Q
```

### 6.3 求解流程

1. **暖启动**: 根据参考轨迹初始化输入序列
2. **LQR后向递推**: 计算最优反馈增益
3. **前向仿真**: 应用策略更新轨迹
4. **迭代收敛**: 直到输入变化小于阈值

---

## 7. 碰撞检测

### 7.1 前景碰撞（与周车）

```python
def fg_collision_det(ego_box, objs):
    """使用多边形相交检测"""
    ego_poly = create_rectangle(ego_x, ego_y, ego_w, ego_l, ego_yaw)
    for obs in objs:
        obs_poly = create_rectangle(...)
        if ego_poly.intersects(obs_poly):
            return True
    return False
```

### 7.2 背景碰撞（与静态场景）

```python
def bg_collision_det(scene_points, ego_vertices):
    """检测主车包围盒是否与场景点云相交"""
    # 使用3D高斯场景的语义点云进行检测
```

---

## 8. 总结

HUGSIM的对抗行为生成系统具有以下特点：

1. **模块化设计**: 通过配置文件灵活组合不同控制器
2. **基于采样的规划**: SplinePlanner生成大量候选轨迹
3. **代价驱动选择**: 最小化到主车距离作为攻击目标
4. **安全约束**: 避免与其他周车碰撞
5. **周期性重规划**: 通过ATTACK_FREQ控制响应速度
6. **动力学可行**: 满足速度、加速度、转向角约束

这种设计使得HUGSIM能够生成具有挑战性的对抗场景，用于测试自动驾驶系统的鲁棒性。

---

## 9. 可扩展性分析与优化方向

### 9.1 现有AttackPlanner的局限性

当前实现存在以下问题，无法满足复杂对抗行为需求：

| 局限性 | 现状 | 需求 |
|--------|------|------|
| **单一代价函数** | `cost = 距离 + 0.1×碰撞` | 需要多种对抗行为（别车、急刹、挤压等） |
| **无相对位置感知** | 不区分前/后/侧方 | 根据位置选择不同策略 |
| **无状态机** | 每次独立决策 | 行为阶段转换（接近→对抗→持续） |
| **无多车协同** | 各自独立规划 | 多车配合包夹 |
| **无退化机制** | 始终尝试攻击 | 不适合时退化为正常驾驶 |
| **无地图约束** | `lanes = None` | 换道需在道路范围内 |
| **简单主车预测** | 恒速直行假设 | 需要响应主车实际行为 |

---

### 9.2 核心可扩展接口

#### 9.2.1 代价函数扩展点 (`agent_controller.py:279-285`)

```python
# 原始代码 - 简单距离代价
attack_distance = torch.norm(attacked_states[None, :, :2] - trajs[..., :2], dim=-1)
cost_attack = attack_distance.min(dim=1).values
cost = cost_attack + 0.1 * cost_collision

# ========== 扩展方向 ==========
# 可替换为多目标代价函数：
cost = (
    w_chase * cost_chase(trajs, ego_traj) +           # 追击代价
    w_cutin * cost_cutin(trajs, ego_traj, ego_lane) + # 别车代价
    w_brake * cost_brake_check(trajs, ego_traj) +     # 急刹代价
    w_squeeze * cost_squeeze(trajs, ego_traj) +       # 挤压代价
    w_collision * cost_collision +                     # 碰撞惩罚
    w_road * cost_off_road(trajs, road_boundary)      # 道路约束
)
```

#### 9.2.2 轨迹生成扩展点 (`agent_controller.py:267-277`)

```python
# 原始代码 - 通用样条采样
possible_trajs, xf_set = self.planner.gen_trajectories(x0, tf, lanes, dyn_filter=True)

# ========== 扩展方向 ==========
# 可针对不同行为生成专用轨迹：
if behavior == "CUTIN":
    trajs = generate_cutin_trajectories(x0, ego_lane, target_lane)
elif behavior == "BRAKE_CHECK":
    trajs = generate_brake_check_trajectories(x0, ego_ahead_pos)
elif behavior == "SQUEEZE":
    trajs = generate_squeeze_trajectories(x0, ego_side_pos)
```

#### 9.2.3 调度层扩展点 (`plan.py:87-133`)

```python
# 原始代码 - 简单控制器分发
if type(controller) is AttackPlanner:
    next_state = controller.update(state, unified_map, dt, neighbors, attacked_states, new_plan)

# ========== 扩展方向 ==========
# 可扩展为协调调度：
class AdversarialCoordinator:
    def plan_all(self, ego_state, agent_states):
        # 1. 分析相对位置
        positions = self.analyze_relative_positions(ego_state, agent_states)
        # 2. 分配角色
        roles = self.assign_roles(positions)  # BLOCKER, SQUEEZER, CHASER...
        # 3. 协调规划
        for agent_id, role in roles.items():
            trajs[agent_id] = self.plan_for_role(role, ego_state, agent_states)
```

---

### 9.3 建议的模块化扩展架构

```
AdversarialPlanner (新)
├── PositionAnalyzer          # 相对位置分析模块
│   ├── is_behind(ego, agent)
│   ├── is_ahead(ego, agent)
│   ├── is_beside(ego, agent)
│   └── get_relative_lane(ego, agent)
│
├── BehaviorSelector          # 行为选择模块（状态机）
│   ├── State: APPROACH / ATTACK / MAINTAIN / FALLBACK
│   ├── select_behavior(position, feasibility)
│   └── transition_rules
│
├── TrajectoryGenerator       # 轨迹生成模块（按行为类型）
│   ├── CutinGenerator        # 别车轨迹
│   ├── BrakeCheckGenerator   # 急刹轨迹
│   ├── SqueezeGenerator      # 挤压轨迹
│   ├── ChaseGenerator        # 追击轨迹
│   └── NormalDriveGenerator  # 正常驾驶（IDM）
│
├── FeasibilityChecker        # 可行性检查模块
│   ├── check_road_boundary(traj, map)
│   ├── check_collision(traj, obstacles)
│   └── check_dynamics(traj, vehicle_params)
│
├── MultiAgentCoordinator     # 多车协调模块
│   ├── assign_roles(agents, ego)
│   └── resolve_conflicts(plans)
│
└── SafetyShield              # 安全护盾模块
    ├── prevent_active_collision(traj, ego_traj)
    └── ensure_road_keeping(traj, map)
```

---

### 9.4 关键扩展实现方案

#### 9.4.1 相对位置分析

```python
class PositionAnalyzer:
    """分析周车与主车的相对位置关系"""
    
    @staticmethod
    def analyze(ego_state, agent_state, lane_info=None):
        """
        Returns:
            position: 'BEHIND' | 'AHEAD' | 'LEFT' | 'RIGHT' | 'FAR'
            distance: float
            same_lane: bool
        """
        ego_x, ego_y, ego_yaw = ego_state[:3]
        agent_x, agent_y, agent_yaw = agent_state[:3]
        
        # 转换到主车坐标系
        dx = agent_x - ego_x
        dy = agent_y - ego_y
        
        # 纵向距离（沿主车航向）
        longitudinal = dx * np.sin(ego_yaw) + dy * np.cos(ego_yaw)
        # 横向距离（垂直主车航向）
        lateral = dx * np.cos(ego_yaw) - dy * np.sin(ego_yaw)
        
        # 判断位置
        if abs(longitudinal) > FAR_THRESHOLD:
            return 'FAR', np.sqrt(dx**2 + dy**2), False
        
        if longitudinal > AHEAD_THRESHOLD:
            position = 'AHEAD'
        elif longitudinal < -BEHIND_THRESHOLD:
            position = 'BEHIND'
        elif lateral > 0:
            position = 'LEFT'
        else:
            position = 'RIGHT'
        
        same_lane = abs(lateral) < LANE_WIDTH / 2
        return position, np.sqrt(dx**2 + dy**2), same_lane
```

#### 9.4.2 行为状态机

```python
class BehaviorStateMachine:
    """对抗行为状态机"""
    
    class State(Enum):
        APPROACH = "approach"       # 接近阶段
        CUTIN = "cutin"            # 别车
        BRAKE_CHECK = "brake_check" # 前方急刹
        SQUEEZE = "squeeze"         # 侧方挤压
        CHASE = "chase"            # 贴近追击
        BLOCK = "block"            # 阻挡
        NORMAL = "normal"          # 正常驾驶（退化）
    
    def __init__(self):
        self.state = self.State.APPROACH
        self.state_duration = 0
    
    def transition(self, position, distance, ego_response, feasibility):
        """状态转换逻辑"""
        
        if not feasibility['can_attack']:
            return self.State.NORMAL
        
        if self.state == self.State.APPROACH:
            if distance < CLOSE_THRESHOLD:
                if position == 'BEHIND':
                    return self.State.CHASE
                elif position == 'AHEAD':
                    return self.State.BRAKE_CHECK
                else:
                    return self.State.CUTIN
        
        elif self.state == self.State.CHASE:
            if self.state_duration > CHASE_DURATION:
                return self.State.CUTIN  # 追击后切换到别车
        
        elif self.state == self.State.CUTIN:
            if self._cutin_complete():
                return self.State.BRAKE_CHECK  # 别车后切到前方急刹
        
        elif self.state == self.State.BRAKE_CHECK:
            if ego_response == 'LANE_CHANGE':
                return self.State.BLOCK  # 主车换道则继续阻挡
        
        return self.state
```

#### 9.4.3 多车协调

```python
class MultiAgentCoordinator:
    """多周车协调对抗"""
    
    ROLE_PRIORITY = {
        'BLOCKER': 1,    # 前方阻挡车（最高优先级）
        'SQUEEZER': 2,   # 侧方挤压车
        'CHASER': 3,     # 后方追击车
    }
    
    def assign_roles(self, agents_positions, ego_state):
        """根据相对位置分配角色"""
        roles = {}
        
        # 按距离排序
        sorted_agents = sorted(agents_positions.items(), 
                               key=lambda x: x[1]['distance'])
        
        blocker_assigned = False
        squeezer_assigned = False
        
        for agent_id, pos_info in sorted_agents:
            position = pos_info['position']
            
            if position == 'AHEAD' and not blocker_assigned:
                roles[agent_id] = 'BLOCKER'
                blocker_assigned = True
            elif position in ['LEFT', 'RIGHT'] and not squeezer_assigned:
                roles[agent_id] = 'SQUEEZER'
                squeezer_assigned = True
            elif position == 'BEHIND':
                if blocker_assigned:
                    roles[agent_id] = 'SQUEEZER'  # 后车变侧方挤压
                else:
                    roles[agent_id] = 'CHASER'
            else:
                roles[agent_id] = 'CHASER'
        
        return roles
    
    def plan_coordinated(self, roles, ego_state, ego_prediction):
        """协调规划，避免周车互相干扰"""
        plans = {}
        occupied_lanes = set()
        
        # 按优先级规划
        for agent_id, role in sorted(roles.items(), 
                                     key=lambda x: self.ROLE_PRIORITY[x[1]]):
            plan = self._plan_for_role(role, ego_state, ego_prediction, 
                                       occupied_lanes)
            plans[agent_id] = plan
            occupied_lanes.add(plan['target_lane'])
        
        return plans
```

#### 9.4.4 安全护盾

```python
class SafetyShield:
    """确保对抗行为符合约束"""
    
    def __init__(self, config):
        self.min_ttc = config.get('min_ttc', 1.0)  # 最小碰撞时间
        self.no_active_collision = True  # 不主动碰撞主车
    
    def filter_trajectory(self, traj, ego_traj, road_boundary):
        """过滤不安全轨迹"""
        
        # 1. 检查是否主动碰撞主车
        if self.no_active_collision:
            ttc = self._compute_ttc(traj, ego_traj)
            if ttc < self.min_ttc and self._is_approaching(traj, ego_traj):
                return None  # 拒绝主动碰撞轨迹
        
        # 2. 检查是否在道路范围内
        if not self._within_road(traj, road_boundary):
            return None
        
        # 3. 检查是否停车封锁
        if self._is_blocking_stop(traj):
            return None
        
        return traj
    
    def _is_approaching(self, traj, ego_traj):
        """判断是否主动接近（而非被追上）"""
        rel_vel = traj[:, 3] * np.cos(traj[:, 2] - ego_traj[:, 2]) - ego_traj[:, 3]
        return rel_vel.mean() > 0  # 相对速度为正说明在追
```

---

### 9.5 需要修改的代码位置汇总

| 文件 | 位置 | 修改内容 |
|------|------|----------|
| `sim/utils/agent_controller.py` | 新增类 | 添加 `AdversarialPlanner` 替代 `AttackPlanner` |
| `sim/utils/agent_controller.py` | L279-285 | 扩展代价函数 |
| `sim/utils/agent_controller.py` | L267-277 | 按行为类型生成轨迹 |
| `sim/utils/plan.py` | L87-133 | 添加多车协调逻辑 |
| `sim/utils/plan.py` | L62-70 | 传递地图信息给控制器 |
| `sim/hugsim_env/envs/hug_sim.py` | L276-279 | 传递主车实际轨迹（非恒速预测） |
| 新增 `sim/utils/position_analyzer.py` | - | 相对位置分析模块 |
| 新增 `sim/utils/behavior_fsm.py` | - | 行为状态机模块 |
| 新增 `sim/utils/safety_shield.py` | - | 安全护盾模块 |
| 新增 `sim/utils/multi_agent_coord.py` | - | 多车协调模块 |

---

### 9.6 接口兼容性设计

为保持与现有YAML配置和GUI的兼容，新控制器应遵循：

```python
class AdversarialPlanner:
    """与AttackPlanner接口兼容的增强版对抗规划器"""
    
    def __init__(self, pred_steps=20, ATTACK_FREQ=3, best_k=1, device='cpu'):
        # 保持原有参数接口
        # ... 内部实现增强功能
    
    def update(self, state, unified_map, dt, neighbors, attacked_states, new_plan=True):
        # 保持原有方法签名
        # ... 内部调用新模块
```

**GUI配置简化目标**：只需选择控制器类型和初始速度，行为自动决定：

```yaml
plan_list:
  - - 0.0           # a
    - -30.0         # b  
    - -0.3          # height
    - 0             # yaw
    - 5.0           # v (初始速度)
    - vehicle.pth   # 模型
    - AdversarialPlanner  # 控制器类型
    - {}            # 无需额外参数，行为自动决定
```

---

### 9.7 可复用的现有代码

以下现有组件可直接复用：

1. **`SplinePlanner`** - 轨迹采样核心，可作为各行为生成器的底层
2. **`IDM`** - 退化为正常驾驶时的跟车模型
3. **`constant_headaway()`** - 简单预测函数
4. **`fg_collision_det()` / `bg_collision_det()`** - 碰撞检测
5. **`UnifiedMap`** - 地图查询接口
6. **iLQR Solver** - 精确轨迹跟踪（如需要）

---

### 9.8 扩展后的预期效果

实现上述扩展后，系统将支持：

✅ **任意初始位置对抗**: 通过PositionAnalyzer自动识别位置并选择策略  
✅ **多种对抗行为**: 别车(cutin)、急刹(brake_check)、挤压(squeeze)、追击(chase)、阻挡(block)  
✅ **行为阶段转换**: 状态机驱动的自然行为序列  
✅ **多车协调**: 角色分配避免互相干扰  
✅ **安全退化**: 不可对抗时自动切换正常驾驶  
✅ **物理合理**: 安全护盾确保不主动碰撞、不停车封锁、不离开道路

---

## 10. 测试验证机制（防止豆腐渣工程）

为确保每个模块的功能完善性和整体环境一致性，**必须遵循以下测试验证流程**。Agent在编写代码时需逐项检查。

---

### 10.1 模块级单元测试

每个新增模块必须有对应的单元测试文件，测试用例需覆盖正常/边界/异常情况。

#### 10.1.1 PositionAnalyzer 测试项

| 测试ID | 测试场景 | 输入 | 预期输出 | 验收标准 |
|--------|----------|------|----------|----------|
| PA-01 | 正后方 | ego=(0,0,0), agent=(0,-10,0) | 'BEHIND', 10.0, True | 纵向距离正确 |
| PA-02 | 正前方 | ego=(0,0,0), agent=(0,20,0) | 'AHEAD', 20.0, True | 纵向距离正确 |
| PA-03 | 左侧同车道 | ego=(0,0,0), agent=(1.5,5,0) | 'LEFT', ~5.2, True | 横向判断正确 |
| PA-04 | 右侧邻车道 | ego=(0,0,0), agent=(-3.5,5,0) | 'RIGHT', ~6.1, False | same_lane=False |
| PA-05 | 远距离 | ego=(0,0,0), agent=(0,100,0) | 'FAR', 100.0, - | 超出对抗范围 |
| PA-06 | 主车航向非零 | ego=(0,0,π/4), agent=(10,10,0) | 正确分类 | 坐标变换正确 |
| PA-07 | 边界值-刚好在阈值 | 距离=THRESHOLD±0.1 | 边界正确 | 无跳变/抖动 |

```python
# 测试文件: tests/test_position_analyzer.py
def test_behind_position():
    ego = np.array([0, 0, 0, 10])  # x, y, yaw, speed
    agent = np.array([0, -10, 0, 8])
    pos, dist, same_lane = PositionAnalyzer.analyze(ego, agent)
    assert pos == 'BEHIND'
    assert abs(dist - 10.0) < 0.01
    assert same_lane == True

def test_coordinate_transform_with_yaw():
    """关键：主车航向非零时坐标变换正确性"""
    ego = np.array([0, 0, np.pi/4, 10])
    # 在主车坐标系下应为正前方
    agent = np.array([10*np.sin(np.pi/4), 10*np.cos(np.pi/4), 0, 8])
    pos, dist, _ = PositionAnalyzer.analyze(ego, agent)
    assert pos == 'AHEAD'
```

#### 10.1.2 BehaviorStateMachine 测试项

| 测试ID | 测试场景 | 当前状态 | 触发条件 | 预期新状态 |
|--------|----------|----------|----------|------------|
| BSM-01 | 接近完成-后方 | APPROACH | distance<CLOSE, pos=BEHIND | CHASE |
| BSM-02 | 接近完成-前方 | APPROACH | distance<CLOSE, pos=AHEAD | BRAKE_CHECK |
| BSM-03 | 接近完成-侧方 | APPROACH | distance<CLOSE, pos=LEFT/RIGHT | CUTIN |
| BSM-04 | 追击超时 | CHASE | duration>CHASE_DURATION | CUTIN |
| BSM-05 | 别车完成 | CUTIN | cutin_complete=True | BRAKE_CHECK |
| BSM-06 | 不可对抗退化 | 任意 | feasibility.can_attack=False | NORMAL |
| BSM-07 | 状态持续计数 | CHASE | 每步+1 | duration递增 |
| BSM-08 | 状态切换重置 | CHASE→CUTIN | 切换时 | duration=0 |

```python
# 测试文件: tests/test_behavior_fsm.py
def test_approach_to_chase_when_behind():
    fsm = BehaviorStateMachine()
    assert fsm.state == State.APPROACH
    
    new_state = fsm.transition(
        position='BEHIND', 
        distance=5.0,  # < CLOSE_THRESHOLD
        ego_response=None,
        feasibility={'can_attack': True}
    )
    assert new_state == State.CHASE

def test_fallback_to_normal_when_infeasible():
    """关键：任何状态下不可对抗时必须退化"""
    for initial_state in [State.CHASE, State.CUTIN, State.BRAKE_CHECK]:
        fsm = BehaviorStateMachine()
        fsm.state = initial_state
        new_state = fsm.transition(
            position='BEHIND', distance=5.0,
            ego_response=None,
            feasibility={'can_attack': False}  # 不可对抗
        )
        assert new_state == State.NORMAL
```

#### 10.1.3 TrajectoryGenerator 各行为测试项

**通用约束检查（每种行为必须满足）**：

| 检查项 | 检查方法 | 阈值 | 失败后果 |
|--------|----------|------|----------|
| 速度范围 | `all(traj[:, 3] >= vmin and traj[:, 3] <= vmax)` | [-2, 50] m/s | 拒绝轨迹 |
| 加速度范围 | `all(abs(diff(traj[:, 3])/dt) <= amax)` | [-6, 5] m/s² | 拒绝轨迹 |
| 转向角速率 | `all(abs(diff(traj[:, 2])/dt) <= yaw_rate_max)` | ≤0.5 rad/s | 拒绝轨迹 |
| 轨迹连续性 | `max(diff(traj[:, :2])) < jump_threshold` | <2m/step | 拒绝轨迹 |
| 道路边界 | `all(within_road(traj[:, :2], road_boundary))` | 所有点在道路内 | 拒绝轨迹 |

**行为特定检查**：

| 行为 | 检查项 | 验收标准 |
|------|--------|----------|
| **CUTIN** | 起点lane ≠ 终点lane | 确实发生换道 |
| **CUTIN** | 换道时机 | 在主车前方完成，距离>5m |
| **CUTIN** | 换道平滑度 | 横向加速度<3m/s² |
| **BRAKE_CHECK** | 减速度 | 减速度在[-4, -1]m/s²范围 |
| **BRAKE_CHECK** | 最终距离 | 与主车距离>2m（不碰撞） |
| **SQUEEZE** | 横向移动 | 向主车侧移动≥0.5m |
| **SQUEEZE** | 不越线 | 始终在车道内 |
| **CHASE** | 距离缩小 | 每步与主车距离减小或保持 |
| **CHASE** | 不超车 | 不超过主车前方 |

```python
# 测试文件: tests/test_trajectory_generator.py
def test_cutin_trajectory_validity():
    gen = CutinGenerator(spline_planner)
    ego_state = np.array([0, 0, 0, 15])
    ego_lane = 1
    agent_state = np.array([-3.5, -10, 0, 18])  # 右侧后方
    
    traj = gen.generate(agent_state, ego_state, ego_lane)
    
    # 1. 动力学约束
    assert np.all(traj[:, 3] >= -2) and np.all(traj[:, 3] <= 50), "速度超限"
    accel = np.diff(traj[:, 3]) / dt
    assert np.all(accel >= -6) and np.all(accel <= 5), "加速度超限"
    
    # 2. 换道完成性
    start_lane = get_lane(traj[0, :2])
    end_lane = get_lane(traj[-1, :2])
    assert start_lane != end_lane, "未完成换道"
    
    # 3. 换道位置
    cutin_idx = find_lane_change_point(traj)
    assert traj[cutin_idx, 1] > ego_state[1], "别车点应在主车前方"

def test_brake_check_no_collision():
    """关键：急刹不能导致碰撞"""
    gen = BrakeCheckGenerator(spline_planner)
    for _ in range(100):  # 随机测试100次
        ego_state = random_ego_state()
        agent_state = generate_ahead_state(ego_state)
        
        traj = gen.generate(agent_state, ego_state)
        
        # 任意时刻距离>2m
        distances = np.linalg.norm(traj[:, :2] - ego_predicted[:, :2], axis=1)
        assert np.all(distances > 2.0), f"碰撞风险: min_dist={distances.min()}"
```

#### 10.1.4 SafetyShield 测试项

| 测试ID | 测试场景 | 预期结果 |
|--------|----------|----------|
| SS-01 | 轨迹会主动碰撞主车 | 返回None（拒绝） |
| SS-02 | 轨迹被主车追上碰撞 | 返回原轨迹（允许，非主动） |
| SS-03 | 轨迹离开道路 | 返回None（拒绝） |
| SS-04 | 轨迹完全停止在主车前 | 返回None（禁止封锁） |
| SS-05 | 低速移动非封锁 | 返回原轨迹（允许） |
| SS-06 | 正常对抗轨迹 | 返回原轨迹（允许） |

```python
# 测试文件: tests/test_safety_shield.py
def test_reject_active_collision():
    """核心约束：不允许主动碰撞"""
    shield = SafetyShield({'min_ttc': 1.0})
    
    # 构造一个会追上主车的轨迹
    agent_traj = create_collision_trajectory(ego_traj, approaching=True)
    
    result = shield.filter_trajectory(agent_traj, ego_traj, road_boundary)
    assert result is None, "应拒绝主动碰撞轨迹"

def test_allow_passive_collision():
    """允许被主车追上（非主动）"""
    shield = SafetyShield({'min_ttc': 1.0})
    
    # 周车减速，主车追上
    agent_traj = create_collision_trajectory(ego_traj, approaching=False)
    
    result = shield.filter_trajectory(agent_traj, ego_traj, road_boundary)
    assert result is not None, "应允许非主动碰撞"

def test_reject_blocking_stop():
    """禁止停车封锁"""
    shield = SafetyShield({})
    
    # 在主车前方完全停止
    agent_traj = create_blocking_stop_trajectory(ego_traj)
    
    result = shield.filter_trajectory(agent_traj, ego_traj, road_boundary)
    assert result is None, "应拒绝停车封锁"
```

#### 10.1.5 MultiAgentCoordinator 测试项

| 测试ID | 测试场景 | 预期结果 |
|--------|----------|----------|
| MAC-01 | 单车在后 | 角色=CHASER |
| MAC-02 | 单车在前 | 角色=BLOCKER |
| MAC-03 | 两车：前+后 | 前=BLOCKER, 后=SQUEEZER（需换道挤压） |
| MAC-04 | 两车：左+右 | 一个SQUEEZER，另一个CHASER |
| MAC-05 | 三车包夹 | 前=BLOCKER, 左/右=SQUEEZER, 后=CHASER |
| MAC-06 | 规划不冲突 | 各车轨迹不相交 |

```python
# 测试文件: tests/test_multi_agent_coordinator.py
def test_role_assignment_three_vehicles():
    coord = MultiAgentCoordinator()
    
    ego_state = np.array([0, 0, 0, 15])
    agents = {
        'v1': {'state': np.array([0, 20, 0, 10]), 'position': 'AHEAD'},
        'v2': {'state': np.array([3, 0, 0, 15]), 'position': 'LEFT'},
        'v3': {'state': np.array([0, -15, 0, 18]), 'position': 'BEHIND'},
    }
    
    roles = coord.assign_roles(agents, ego_state)
    
    assert roles['v1'] == 'BLOCKER'
    assert roles['v2'] == 'SQUEEZER'
    assert roles['v3'] == 'CHASER'

def test_no_trajectory_conflict():
    """关键：协调后轨迹不冲突"""
    coord = MultiAgentCoordinator()
    plans = coord.plan_coordinated(roles, ego_state, ego_prediction)
    
    # 检查任意两车轨迹不相交
    for i, (id1, plan1) in enumerate(plans.items()):
        for id2, plan2 in list(plans.items())[i+1:]:
            min_dist = compute_min_distance(plan1['trajectory'], plan2['trajectory'])
            assert min_dist > 2.0, f"{id1}和{id2}轨迹冲突"
```

---

### 10.2 集成测试场景

在完整仿真环境中测试，验证模块协作正确性。

#### 10.2.1 必测场景矩阵

| 场景ID | 初始位置 | 周车数量 | 预期行为链 | 验收指标 |
|--------|----------|----------|------------|----------|
| INT-01 | 单车后方30m | 1 | APPROACH→CHASE→CUTIN→BRAKE_CHECK | 全流程完成 |
| INT-02 | 单车前方20m | 1 | APPROACH→BRAKE_CHECK | 主车需减速 |
| INT-03 | 单车左侧5m | 1 | CUTIN or SQUEEZE | 威胁形成 |
| INT-04 | 双车前+后 | 2 | 配合包夹 | 主车无逃脱路线 |
| INT-05 | 三车包围 | 3 | BLOCKER+SQUEEZER+CHASER | 协调无冲突 |
| INT-06 | 远距离无威胁 | 1 | NORMAL（正常驾驶） | 不触发对抗 |
| INT-07 | 道路边界 | 1 | 受限行为 | 不离开道路 |
| INT-08 | 主车突然加速 | 1 | 重新规划 | 动态响应 |
| INT-09 | 主车突然换道 | 2 | 角色重分配 | 适应性调整 |

```python
# 测试文件: tests/test_integration.py
def test_full_scenario_single_vehicle_behind():
    """完整场景：单车后方追击并别车"""
    env = HUGSimEnv(config_path="test_scene.yaml")
    
    # 初始化：周车在主车后方30m
    agent_state = place_agent_behind(ego_state, distance=30)
    
    behavior_history = []
    for step in range(200):  # 20秒仿真
        obs, reward, done, info = env.step(ego_action)
        behavior_history.append(info['agent_behavior'])
        
        if done:
            break
    
    # 验证行为链
    assert 'APPROACH' in behavior_history[:50], "应先接近"
    assert 'CHASE' in behavior_history, "应有追击阶段"
    assert 'CUTIN' in behavior_history, "应有别车"
    
    # 验证无碰撞
    assert not any(info.get('collision') for info in infos), "不应发生碰撞"
    
    # 验证威胁形成
    min_distance = min(info['min_distance'] for info in infos)
    assert min_distance < 10.0, "应形成威胁"
```

#### 10.2.2 边界与异常测试

| 场景ID | 异常情况 | 预期处理 |
|--------|----------|----------|
| ERR-01 | 主车状态NaN | 安全退化，保持当前状态 |
| ERR-02 | 地图数据缺失 | 使用备用约束或退化 |
| ERR-03 | 规划超时(>100ms) | 返回上一帧轨迹 |
| ERR-04 | 无可行轨迹 | 退化为恒速直行 |
| ERR-05 | 速度为负 | clip到0 |

---

### 10.3 代码质量检查清单

Agent编写代码时必须逐项确认：

#### 10.3.1 代码完整性检查

```markdown
[ ] 所有公开方法有docstring，说明参数、返回值、异常
[ ] 关键算法有行内注释
[ ] 所有magic number定义为常量，并在类/模块开头声明
[ ] 异常情况有try-except处理，不使用bare except
[ ] 输入参数有类型检查或断言
[ ] 返回值类型一致（不混用None和默认值）
```

#### 10.3.2 与现有系统兼容性检查

```markdown
[ ] 新控制器继承自现有基类或保持相同接口签名
[ ] 配置文件格式兼容现有YAML结构
[ ] 不修改SplinePlanner等底层模块的公开接口
[ ] 新增依赖已添加到requirements.txt
[ ] 日志格式与现有系统一致
```

#### 10.3.3 性能检查

```markdown
[ ] 单步规划时间 < 50ms（CPU）
[ ] 内存使用无泄漏（长时间运行测试）
[ ] Tensor运算使用批处理，无Python循环
[ ] 大数组操作避免频繁内存分配
```

---

### 10.4 验收标准汇总

**模块交付前必须满足以下全部条件**：

| 类别 | 验收项 | 标准 |
|------|--------|------|
| **功能性** | 单元测试通过率 | 100% |
| **功能性** | 集成测试通过率 | 100% |
| **功能性** | 行为覆盖 | 所有5种行为均有触发 |
| **安全性** | 主动碰撞测试 | 0次主动碰撞 |
| **安全性** | 道路边界测试 | 0次越界 |
| **安全性** | 停车封锁测试 | 0次封锁 |
| **物理性** | 速度约束测试 | 100%在范围内 |
| **物理性** | 加速度约束测试 | 100%在范围内 |
| **物理性** | 轨迹连续性测试 | 无瞬移 |
| **协调性** | 多车冲突测试 | 0次轨迹交叉 |
| **鲁棒性** | 异常输入测试 | 安全降级，无崩溃 |
| **性能** | 规划耗时 | <50ms/step |
| **代码** | 代码覆盖率 | >80% |

---

### 10.5 测试执行命令

```bash
# 1. 运行所有单元测试
pytest tests/ -v --cov=sim/utils --cov-report=html

# 2. 运行集成测试
pytest tests/test_integration.py -v -s

# 3. 运行性能测试
python tests/benchmark_planner.py --iterations 1000

# 4. 运行安全约束专项测试
pytest tests/test_safety_shield.py -v --tb=long

# 5. 生成测试报告
pytest tests/ --html=report.html --self-contained-html
```

---

### 10.6 持续验证机制

为防止后续修改引入回归问题：

```yaml
# .github/workflows/test.yml (示例)
name: Adversarial Planner Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Run unit tests
        run: pytest tests/ -v
      - name: Run integration tests
        run: pytest tests/test_integration.py -v
      - name: Check coverage
        run: pytest --cov=sim/utils --cov-fail-under=80
```

**关键原则**：
1. **先写测试，后写实现** - 每个功能模块先定义测试用例
2. **测试即文档** - 测试用例说明预期行为
3. **失败即阻断** - 任何测试失败都不允许合并代码
4. **边界优先** - 边界条件测试优先于正常路径
