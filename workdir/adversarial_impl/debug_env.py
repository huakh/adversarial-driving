#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
debug_env.py - 调试脚本：分步骤测试闭环测试流水线
"""

import sys
import os
import time
import traceback

# 设置 Python 路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

print(f"[DEBUG] Project root: {project_root}")
print(f"[DEBUG] Python path: {sys.path[:3]}")

def test_step(name, func):
    """执行测试步骤并捕获异常"""
    print(f"\n{'='*60}")
    print(f"[TEST] {name}")
    print('='*60)
    start = time.time()
    try:
        result = func()
        elapsed = time.time() - start
        print(f"[PASS] {name} - {elapsed:.2f}s")
        return True, result
    except Exception as e:
        elapsed = time.time() - start
        print(f"[FAIL] {name} - {elapsed:.2f}s")
        print(f"[ERROR] {type(e).__name__}: {e}")
        traceback.print_exc()
        return False, None


def step1_imports():
    """测试导入"""
    print("[DEBUG] Importing gymnasium...")
    import gymnasium
    print("[DEBUG] Importing hugsim_env...")
    import hugsim_env
    print("[DEBUG] Importing OmegaConf...")
    from omegaconf import OmegaConf
    print("[DEBUG] All basic imports successful")
    return True


def step2_load_configs():
    """测试加载配置"""
    from omegaconf import OmegaConf
    
    scenario_path = "workdir/configs/adversarial_scenarios/adversarial_config_ws_1_167.yaml"
    base_path = "configs/sim/nuscenes_base_local.yaml"
    camera_path = "configs/sim/nuscenes_camera.yaml"
    kinematic_path = "configs/sim/kinematic.yaml"
    
    print(f"[DEBUG] Loading scenario: {scenario_path}")
    scenario_config = OmegaConf.load(scenario_path)
    print(f"[DEBUG] Scene name: {scenario_config.scene_name}")
    print(f"[DEBUG] Plan list count: {len(scenario_config.plan_list)}")
    
    print(f"[DEBUG] Loading base config: {base_path}")
    base_config = OmegaConf.load(base_path)
    
    print(f"[DEBUG] Loading camera config: {camera_path}")
    camera_config = OmegaConf.load(camera_path)
    
    print(f"[DEBUG] Loading kinematic config: {kinematic_path}")
    kinematic_config = OmegaConf.load(kinematic_path)
    
    cfg = OmegaConf.merge(
        {"scenario": scenario_config},
        {"base": base_config},
        {"camera": camera_config},
        {"kinematic": kinematic_config}
    )
    
    # 加载模型配置
    model_path = os.path.join(cfg.base.model_base, cfg.scenario.scene_name)
    print(f"[DEBUG] Model path: {model_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")
    
    model_config_path = os.path.join(model_path, 'cfg.yaml')
    print(f"[DEBUG] Loading model config: {model_config_path}")
    model_config = OmegaConf.load(model_config_path)
    cfg.update(model_config)
    
    print(f"[DEBUG] Final config keys: {list(cfg.keys())}")
    return cfg


def step3_check_files(cfg):
    """检查所有必需文件"""
    files_to_check = [
        (os.path.join(cfg.model_path, 'ground_param.pkl'), "Ground params"),
        (os.path.join(cfg.model_path, 'scene.pth'), "Scene model"),
    ]
    
    # 检查车辆模型
    for plan in cfg.scenario.plan_list:
        model_dir = plan[5]
        if not os.path.isabs(model_dir):
            model_dir = os.path.join(cfg.base.realcar_path, model_dir)
        gs_path = os.path.join(model_dir, 'gs.pth')
        wlh_path = os.path.join(model_dir, 'wlh.json')
        files_to_check.append((gs_path, f"Car model {plan[5]}"))
        files_to_check.append((wlh_path, f"Car WLH {plan[5]}"))
    
    all_exist = True
    for path, desc in files_to_check:
        exists = os.path.exists(path)
        status = "✓" if exists else "✗"
        size = os.path.getsize(path) if exists else 0
        print(f"  {status} {desc}: {path} ({size/1024/1024:.1f}MB)")
        if not exists:
            all_exist = False
    
    if not all_exist:
        raise FileNotFoundError("Some required files are missing")
    return True


def step4_apply_monkey_patch():
    """测试 Monkey Patch"""
    print("[DEBUG] Applying monkey patch...")
    
    from workdir.adversarial_impl import plan_adversarial
    from workdir.adversarial_impl import hug_sim_adversarial
    
    import hugsim_env.envs.hug_sim
    hugsim_env.envs.hug_sim.HUGSimEnv = hug_sim_adversarial.HUGSimEnv
    
    import hugsim_env.envs
    hugsim_env.envs.HUGSimEnv = hug_sim_adversarial.HUGSimEnv
    
    import sim.utils.plan
    sim.utils.plan.planner = plan_adversarial.planner
    sim.utils.plan.UnifiedMap = plan_adversarial.UnifiedMap
    
    print("[DEBUG] Monkey patch applied successfully")
    return True


def step5_create_env(cfg, output):
    """测试创建环境"""
    import gymnasium
    
    print(f"[DEBUG] Output directory: {output}")
    os.makedirs(output, exist_ok=True)
    
    print("[DEBUG] Creating gymnasium environment...")
    print("[DEBUG] This may take a while (loading Gaussian models)...")
    
    env = gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=output)
    print("[DEBUG] Environment created successfully!")
    return env


def step6_reset_env(env):
    """测试环境重置"""
    print("[DEBUG] Resetting environment...")
    obs, info = env.reset()
    print(f"[DEBUG] Observation keys: {list(obs.keys())}")
    print(f"[DEBUG] Info keys: {list(info.keys())}")
    print(f"[DEBUG] Ego position: {info.get('ego_pos', 'N/A')}")
    return obs, info


def main():
    print("\n" + "="*60)
    print("   闭环测试流水线调试")
    print("="*60)
    
    os.chdir(project_root)
    print(f"[DEBUG] Working directory: {os.getcwd()}")
    
    # Step 1: 测试导入
    success, _ = test_step("Step 1: 导入模块", step1_imports)
    if not success:
        return
    
    # Step 2: 加载配置
    success, cfg = test_step("Step 2: 加载配置文件", step2_load_configs)
    if not success:
        return
    
    # Step 3: 检查文件
    success, _ = test_step("Step 3: 检查必需文件", lambda: step3_check_files(cfg))
    if not success:
        return
    
    # Step 4: Monkey Patch
    success, _ = test_step("Step 4: 应用 Monkey Patch", step4_apply_monkey_patch)
    if not success:
        return
    
    # Step 5: 创建环境
    output = "/tmp/debug_adversarial_env"
    success, env = test_step("Step 5: 创建 Gymnasium 环境", lambda: step5_create_env(cfg, output))
    if not success:
        return
    
    # Step 6: 重置环境
    success, (obs, info) = test_step("Step 6: 重置环境", lambda: step6_reset_env(env))
    if not success:
        return
    
    print("\n" + "="*60)
    print("   ✅ 所有测试通过！环境创建和重置正常工作")
    print("   问题可能在 LTF 客户端通信或 Named Pipe 部分")
    print("="*60)


if __name__ == "__main__":
    main()
