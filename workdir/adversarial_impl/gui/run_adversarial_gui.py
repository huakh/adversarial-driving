#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_adversarial_gui.py - 对抗场景配置 GUI 入口点

基于: gui/app.py
修改内容:
    1. 使用修改后的静态文件（支持 AdversarialController v7.0）
    2. 添加对抗模式说明

使用方法:
    cd /home/huakanghui/code/HUGSIM
    source activate_hugsim.sh
    
    # 启动 GUI（选择场景）
    python workdir/adversarial_impl/gui/run_adversarial_gui.py \
        --scene assets/scenes/nuscenes/<scene_name> \
        --car_folder assets/3DRealCar_V1/splats

    # 然后在浏览器中打开 http://127.0.0.1:5000

注意: 
    - 原 gui/app.py 保持不变
    - 此脚本使用修改后的静态文件
"""

import argparse
import numpy as np
import os
import sys
import pickle
from flask import Flask, render_template, request, jsonify, send_from_directory
from scipy.spatial.transform import Rotation as SCR
from glob import glob

# 确保项目根目录在 Python 路径中
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 获取当前脚本所在目录
GUI_DIR = os.path.dirname(os.path.abspath(__file__))

# 创建 Flask 应用，使用修改后的模板和静态文件
app = Flask(
    __name__,
    template_folder=os.path.join(GUI_DIR, 'templates'),
    static_folder=os.path.join(GUI_DIR, 'static')
)

parser = argparse.ArgumentParser(description="Adversarial Scenario Configuration GUI")
parser.add_argument("--scene", type=str, required=True, help="Path to the scene file")
parser.add_argument("--car_folder", type=str, required=True, help="Path to the car directories")
parser.add_argument("--port", type=int, default=5000, help="Port to run the server on")
args = parser.parse_args()

# 检查场景文件 - 使用绝对路径解决 send_from_directory 问题
splat_file = os.path.join(args.scene, 'vis', 'scene.splat')
splat_file = os.path.abspath(splat_file)  # 转换为绝对路径
if not os.path.exists(splat_file):
    print(f"错误: 场景文件 {splat_file} 不存在")
    print(f"请确保已经导出场景可视化文件")
    print(f"可用的场景目录: {args.scene}")
    sys.exit(1)

SCENE_FILE_PATH = splat_file
print(f"场景文件: {SCENE_FILE_PATH}")
SCENE_FILE_DIR = os.path.dirname(SCENE_FILE_PATH)  # 现在是绝对路径
SCENE_FILE_NAME = os.path.basename(SCENE_FILE_PATH)
SMT_FILE_NAME = 'semantic.ply'

# 车辆模型目录 - 也使用绝对路径
CAR_FOLDER_PATH = os.path.abspath(args.car_folder)
if not os.path.exists(CAR_FOLDER_PATH):
    print(f"错误: 车辆模型目录 {CAR_FOLDER_PATH} 不存在")
    sys.exit(1)

# 场景基础路径（用于 ground_param.pkl）
SCENE_BASE_PATH = os.path.abspath(args.scene)

# 场景名称（目录名，如 scene-0383）
SCENE_NAME = os.path.basename(args.scene.rstrip('/'))
print(f"场景名称: {SCENE_NAME}")

CAR_FILES = [os.path.basename(splat) for splat in glob(os.path.join(CAR_FOLDER_PATH, '*.splat'))]
print(f"可用车辆模型: {len(CAR_FILES)} 个")


@app.route('/')
def index():
    return render_template('index.html', scene_file=SCENE_FILE_NAME, car_files=CAR_FILES, smt_file=SMT_FILE_NAME, scene_name=SCENE_NAME)


@app.route('/scene/<path:filename>')
def serve_scene_file(filename):
    return send_from_directory(SCENE_FILE_DIR, filename)


@app.route('/smt/<path:filename>')
def serve_semanticfile(filename):
    return send_from_directory(SCENE_FILE_DIR, filename)


@app.route('/car/<path:filename>')
def serve_car_file(filename):
    return send_from_directory(CAR_FOLDER_PATH, filename)


@app.route('/get_height', methods=['POST'])
def get_height():
    data = request.json
    x = data.get('x')
    z = data.get('z')
    try:
        y = calculate_height(x, z)
        return jsonify({"y": y})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def dense_cam_poses(cam_poses, cmds):
    """插值相机位姿"""
    for i in range(4):
        dense_poses = []
        dense_cmds = []
        for i in range(cam_poses.shape[0]-1):
            cam1 = cam_poses[i]
            cam2 = cam_poses[i+1]
            dense_poses.append(cam1)
            dense_cmds.append(cmds[i])
            if np.linalg.norm(cam1[:3, 3]-cam2[:3, 3]) > 0.2:
                euler1 = SCR.from_matrix(cam1[:3, :3]).as_euler("XYZ")
                euler2 = SCR.from_matrix(cam2[:3, :3]).as_euler("XYZ")
                interp_euler = (euler1 + euler2) / 2
                interp_trans = (cam1[:3, 3] + cam2[:3, 3]) / 2
                interp_pose = np.eye(4)
                interp_pose[:3, :3] = SCR.from_euler("XYZ", interp_euler).as_matrix()
                interp_pose[:3, 3] = interp_trans
                dense_poses.append(interp_pose)
                dense_cmds.append(cmds[i])
        dense_poses.append(cam_poses[-1])
        dense_poses = np.stack(dense_poses)
        cam_poses = dense_poses
        cmds = dense_cmds
        
    return cam_poses, cmds


def calculate_height(u, v):
    """计算给定位置的高度"""
    ground_param_path = os.path.join(SCENE_BASE_PATH, 'ground_param.pkl')
    if not os.path.exists(ground_param_path):
        return 0.0  # 如果没有地面参数，返回默认高度
    
    with open(ground_param_path, 'rb') as f:
        cam_poses, cam_heights, commands = pickle.load(f)
        cam_poses, commands = dense_cam_poses(cam_poses, commands)
    cam_dist = np.sqrt(
        (cam_poses[:, 0, 3] - u)**2 + (cam_poses[:, 2, 3] - v)**2
    )
    nearest_cam_idx = np.argmin(cam_dist, axis=0)
    nearest_c2w = cam_poses[nearest_cam_idx]

    nearest_w2c = np.linalg.inv(nearest_c2w)
    uhv_local = nearest_w2c[:3, :3] @ np.array([u, 0, v]) + nearest_w2c[:3, 3]
    uhv_local[1] = 0
    uhv_world = nearest_c2w[:3, :3] @ uhv_local + nearest_c2w[:3, 3]
    return uhv_world[1]


if __name__ == '__main__':
    print("\n" + "="*60)
    print("   🎯 对抗场景配置 GUI v7.0")
    print("   Adversarial Scenario Configuration")
    print("="*60)
    print(f"\n场景: {args.scene}")
    print(f"车辆模型目录: {args.car_folder}")
    print(f"可用车辆: {len(CAR_FILES)} 个")
    print(f"\n在浏览器中打开: http://127.0.0.1:{args.port}")
    print("\n使用说明:")
    print("  1. 点击点云选择车辆位置")
    print("  2. 拖动确定车辆方向")
    print("  3. 点击 'Insert the Vehicle' 插入车辆")
    print("  4. 在右侧表格中选择 'AdversarialController' 控制器")
    print("  5. 设置初始速度")
    print("  6. 点击 'Save Configurations' 下载 YAML")
    print("  7. 使用 run_adversarial.py 运行闭环测试")
    print("\n✅ v7.0 模块化架构:")
    print("  - 自动根据位置选择对抗策略 (CHASE/CUTIN/BRAKE/BLOCK)")
    print("  - 物理约束 + 安全护盾自动生效")
    print("  - RoadBoundaryEstimator提供道路边界约束(无需HD地图)")
    print("\n" + "="*60 + "\n")
    
    app.run(debug=False, port=args.port)

