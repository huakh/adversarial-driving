#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_adversarial.py - 对抗驾驶行为测试入口点 v7.0

基于: closed_loop.py
修改内容:
    1. Monkey Patch（延迟导入）
    2. 对抗控制器统计信息保存
    3. v6.0: 增强日志保存（phase, slot_error等）
    4. v6.2: 前置条件检查 + 智能兜底 + squeeze泛化
    5. v7.0: RoadBoundaryEstimator提供道路边界约束(无需HD地图)

与HUGSIM完全耦合的对抗测试入口。
"""

import sys
import os
import subprocess
from datetime import datetime

# v8.18: 禁用输出缓冲，确保终端实时显示
os.environ['PYTHONUNBUFFERED'] = '1'

# ===== 关键：设置 Python 路径 =====
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# ===== 先导入标准库和轻量模块 =====
import gymnasium
import hugsim_env  # 触发原始环境注册
from argparse import ArgumentParser
from sim.utils.sim_utils import traj2control, traj_transform_to_global
import pickle
import json
import yaml
from sim.utils.launch_ad import launch, check_alive
from omegaconf import OmegaConf
import open3d as o3d
from sim.utils.score_calculator import hugsim_evaluate
import numpy as np
from moviepy import ImageSequenceClip


def get_git_commit(path):
    """获取git commit hash"""
    try:
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=path,
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except:
        return "unknown"


def save_version_info(output, dt=0.2):
    """保存版本信息（v7.0）"""
    info = {
        "hugsim_commit": get_git_commit(project_root),
        "adversarial_impl_version": "v6.2",
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version,
        "dt": dt,
        "fps": 1.0 / dt if dt > 0 else 5.0,
        "state_machine": "APPROACH -> ENGAGE -> FOLLOW",
        "v6.2_features": {
            "precondition_check": "横向策略前置条件检查",
            "smart_fallback": "配置错误时自动降级到纵向策略",
            "squeeze_generalization": "squeeze支持从任意位置工作"
        }
    }
    
    version_path = os.path.join(output, 'version_info.json')
    with open(version_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    
    print(f"[Adversarial v6.2] Version info saved to {version_path}", flush=True)
    return info


def apply_monkey_patch():
    """在创建环境前应用 Monkey Patch"""
    from workdir.adversarial_impl import plan_adversarial
    from workdir.adversarial_impl import hug_sim_adversarial
    
    # 替换 HUGSimEnv
    import hugsim_env.envs.hug_sim
    hugsim_env.envs.hug_sim.HUGSimEnv = hug_sim_adversarial.HUGSimEnv
    
    import hugsim_env.envs
    hugsim_env.envs.HUGSimEnv = hug_sim_adversarial.HUGSimEnv
    
    # 替换 planner
    import sim.utils.plan
    sim.utils.plan.planner = plan_adversarial.planner
    sim.utils.plan.UnifiedMap = plan_adversarial.UnifiedMap
    
    print("[Adversarial v6.2] Monkey patch applied", flush=True)
    print("  - 三阶段状态机: APPROACH → ENGAGE → FOLLOW", flush=True)
    print("  - 全局碰撞检查: 已启用", flush=True)
    print("  - v6.2新增: 前置条件检查 + 智能兜底 + squeeze泛化", flush=True)


def to_video(observations, output_path):
    """将观测序列转换为视频"""
    frames = []
    for obs in observations:
        row1 = np.concatenate([obs['CAM_FRONT_LEFT'], obs['CAM_FRONT'], obs['CAM_FRONT_RIGHT']], axis=1)
        row2 = np.concatenate([obs['CAM_BACK_RIGHT'], obs['CAM_BACK'], obs['CAM_BACK_LEFT']], axis=1)
        frame = np.concatenate([row1, row2], axis=0)
        frames.append(frame)
    clip = ImageSequenceClip(frames, fps=4)
    clip.write_videofile(output_path)


def save_adversarial_stats(env, output, dt=0.2):
    """
    保存对抗控制器的统计信息 v2.0
    支持新的 AdversarialController 模块化架构
    """
    from workdir.adversarial_impl.adversarial_controller import AdversarialController
    
    unwrapped_env = env.unwrapped
    if hasattr(unwrapped_env, 'planner') and unwrapped_env.planner is not None:
        controller_stats = {}
        
        video_fps = 1.0 / dt if dt > 0 else 5.0
        
        for agent_id, controller in unwrapped_env.planner.controller.items():
            if isinstance(controller, AdversarialController):
                # v2.0: 获取统计信息
                if hasattr(controller, 'get_statistics'):
                    stats = controller.get_statistics()
                    serializable_stats = _make_serializable(stats)
                    controller_stats[agent_id] = serializable_stats
        
        # 保存adversarial_stats.json
        if controller_stats:
            stats_path = os.path.join(output, 'adversarial_stats.json')
            with open(stats_path, 'w', encoding='utf-8') as f:
                json.dump(controller_stats, f, indent=2, ensure_ascii=False, default=str)
            print(f"[Adversarial v2.0] Statistics saved to {stats_path}")
            
            # 打印摘要
            for agent_id, stats in controller_stats.items():
                current_behavior = stats.get('current_behavior', 'unknown')
                current_phase = stats.get('current_phase', 'unknown')
                total_steps = stats.get('total_steps', 0)
                fallback_count = stats.get('fallback_count', 0)
                print(f"  {agent_id}: behavior={current_behavior}, "
                      f"phase={current_phase}, "
                      f"steps={total_steps}, "
                      f"fallbacks={fallback_count}")
        
        # v2.0: 保存meta.yaml
        meta_path = os.path.join(output, 'meta.yaml')
        meta_data = {
            "adversarial_controllers": list(controller_stats.keys()),
            "video_fps": video_fps,
            "dt": dt,
            "total_controllers": len(controller_stats),
            "code_version": "v2.0",
            "architecture": "modular (PositionAnalyzer -> BehaviorSelector -> TrajectoryGenerator)"
        }
        with open(meta_path, 'w', encoding='utf-8') as f:
            yaml.dump(meta_data, f, default_flow_style=False, allow_unicode=True)
        print(f"[Adversarial v2.0] Meta saved to {meta_path}")
        
        return controller_stats
    return None


def _make_serializable(obj):
    """递归将对象转换为可JSON序列化的格式"""
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    elif hasattr(obj, 'item'):
        return obj.item()
    elif isinstance(obj, dict):
        return {str(k): _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(item) for item in obj]
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    elif isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    else:
        return str(obj)


def wait_for_ad_ready(output, timeout=180):
    """
    等待 AD 客户端就绪
    通过检查 output.txt 中是否包含 'Ready for recieving' 来判断
    """
    import time
    output_txt = os.path.join(output, 'output.txt')
    start = time.time()
    print(f"[Adversarial v6.2] Waiting for AD client to be ready (timeout={timeout}s)...", flush=True)
    
    while time.time() - start < timeout:
        if os.path.exists(output_txt):
            try:
                with open(output_txt, 'r') as f:
                    content = f.read()
                    if 'Ready for recieving' in content:
                        elapsed = time.time() - start
                        print(f"[Adversarial v6.2] AD client ready after {elapsed:.1f}s", flush=True)
                        # 额外等待2秒，确保AD客户端进入pipe.read()状态
                        time.sleep(2)
                        print(f"[Adversarial v6.2] Starting pipe communication...", flush=True)
                        return True
            except:
                pass
        time.sleep(1)
        # 每10秒打印一次状态
        elapsed = time.time() - start
        if int(elapsed) % 10 == 0 and int(elapsed) > 0:
            print(f"[Adversarial v6.2] Still waiting for AD client... {elapsed:.0f}s", flush=True)
    
    print(f"[Adversarial v6.2] WARNING: AD client not ready after {timeout}s", flush=True)
    return False


def create_gym_env(cfg, output, wait_for_ad=True):
    """创建并运行仿真环境 (与原始 closed_loop.py 相同的流程)"""
    
    # 获取dt用于版本信息
    dt = cfg.kinematic.dt if hasattr(cfg, 'kinematic') and hasattr(cfg.kinematic, 'dt') else 0.2
    
    # 直接创建环境，不等待AD客户端（与原始closed_loop.py一致）
    # AD客户端会阻塞在pipe.read()直到我们写入数据
    print("[Adversarial v6.2] Creating gymnasium environment...", flush=True)
    env = gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=output)
    save_version_info(output, dt)

    observations_save, infos_save = [], []
    print("[Adversarial v6.2] Resetting environment...", flush=True)
    obs, info = env.reset()
    done = False
    cnt = 0
    save_data = {'type': 'closeloop', 'frames': []}

    obs_pipe = os.path.join(output, 'obs_pipe')
    plan_pipe = os.path.join(output, 'plan_pipe')
    if not os.path.exists(obs_pipe):
        os.mkfifo(obs_pipe)
    if not os.path.exists(plan_pipe):
        os.mkfifo(plan_pipe)
    
    # 关键修复: 等待 AD 客户端就绪后再开始管道通信
    if wait_for_ad:
        if not wait_for_ad_ready(output, timeout=180):
            print("[Adversarial v6.2] ERROR: AD client not ready, aborting")
            return None
    
    print('[Adversarial v6.2] Ready for simulation', flush=True)

    obs, info = None, None
    while not done:
        if obs is None or info is None:
            obs, info = env.reset()
        observations_save.append(obs['rgb'])
        infos_save.append(info)

        print('ego pose', info['ego_pos'], flush=True)

        with open(obs_pipe, "wb") as pipe:
            # v8.17: 使用protocol=3确保与Python 3.9 AD客户端兼容
            pipe.write(pickle.dumps((obs, info), protocol=3))
        with open(plan_pipe, "rb") as pipe:
            plan_traj = pickle.loads(pipe.read())

        if plan_traj is not None:
            acc, steer_rate = traj2control(plan_traj, info)
            action = {'acc': acc, 'steer_rate': steer_rate}
            obs, reward, terminated, truncated, info = env.step(action)
            cnt += 1
            done = terminated or truncated or cnt > 400

            # 保存轨迹数据（仅在 plan_traj 有效时）
            imu_plan_traj = plan_traj[:, [1, 0]]
            imu_plan_traj[:, 1] *= -1
            global_traj = traj_transform_to_global(imu_plan_traj, info['ego_box'])
            save_data['frames'].append({
                'time_stamp': info['timestamp'],
                'is_key_frame': True,
                'ego_box': info['ego_box'],
                'obj_boxes': info['obj_boxes'],
                'obj_names': ['car' for _ in info['obj_boxes']],
                'planned_traj': {
                    'traj': global_traj,
                    'timestep': 0.5
                },
                'collision': info['collision'],
                'rc': info['rc']
            })
        else:
            print("[Adversarial v6.2] AD algorithm crashed", flush=True)
            done = True

    with open(obs_pipe, "wb") as pipe:
        pipe.write(pickle.dumps('Done', protocol=3))

    # v6.0: 保存对抗控制器统计和日志
    save_adversarial_stats(env, output, dt)

    with open(os.path.join(output, 'data.pkl'), 'wb') as wf:
        pickle.dump([save_data], wf)
        
    to_video(observations_save, os.path.join(output, 'video.mp4'))
    with open(os.path.join(output, 'infos.pkl'), 'wb') as wf:
        pickle.dump(infos_save, wf)
    
    ground_xyz = np.asarray(o3d.io.read_point_cloud(os.path.join(output, 'ground.ply')).points)
    scene_xyz = np.asarray(o3d.io.read_point_cloud(os.path.join(output, 'scene.ply')).points)
    results = hugsim_evaluate([save_data], ground_xyz, scene_xyz)
    with open(os.path.join(output, 'eval.json'), 'w') as f:
        json.dump(results, f)
    
    print(f"\n[Adversarial v6.2] Simulation completed! Steps: {cnt}", flush=True)
    print(f"[Adversarial v6.2] Output directory: {output}", flush=True)
    
    return env


if __name__ == "__main__":
    parser = ArgumentParser(description="Adversarial Driving Behavior Testing (v6.2)")
    parser.add_argument("--scenario_path", type=str, required=True)
    parser.add_argument("--base_path", type=str, required=True)
    parser.add_argument("--camera_path", type=str, required=True)
    parser.add_argument("--kinematic_path", type=str, required=True)
    parser.add_argument('--ad', default="uniad")
    parser.add_argument('--ad_cuda', default="1")
    parser.add_argument('--output_name', type=str, default=None, 
                        help="自定义输出目录名称，默认使用YAML文件名")
    args = parser.parse_args()

    scenario_config = OmegaConf.load(args.scenario_path)
    base_config = OmegaConf.load(args.base_path)
    camera_config = OmegaConf.load(args.camera_path)
    kinematic_config = OmegaConf.load(args.kinematic_path)
    cfg = OmegaConf.merge(
        {"scenario": scenario_config},
        {"base": base_config},
        {"camera": camera_config},
        {"kinematic": kinematic_config}
    )
    cfg.base.output_dir = os.path.join(cfg.base.output_dir, args.ad)

    model_path = os.path.join(cfg.base.model_base, cfg.scenario.scene_name)
    model_config = OmegaConf.load(os.path.join(model_path, 'cfg.yaml'))
    cfg.update(model_config)
    
    # 修复：使用YAML文件名作为输出目录名称
    if args.output_name:
        output_name = args.output_name
    else:
        # 默认使用YAML文件名（不含扩展名）
        output_name = os.path.splitext(os.path.basename(args.scenario_path))[0]
    output = os.path.join(cfg.base.output_dir, output_name)
    os.makedirs(output, exist_ok=True)

    # ===== 在创建环境前应用 Monkey Patch =====
    apply_monkey_patch()

    if args.ad == 'uniad':
        ad_path = cfg.base.uniad_path
    elif args.ad == 'vad':
        ad_path = cfg.base.vad_path
    elif args.ad == 'ltf':
        ad_path = cfg.base.ltf_path
    else:
        raise NotImplementedError
    
    process = launch(ad_path, args.ad_cuda, output)
    try:
        create_gym_env(cfg, output)
        check_alive(process)
    except Exception as e:
        import traceback
        traceback.print_exc()
        process.kill()
