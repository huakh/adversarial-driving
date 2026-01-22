#!/bin/bash
#SBATCH --job-name=adversarial_sim       # 作业名称
#SBATCH --output=logs/adversarial_%j.log # 输出日志（%j为作业ID）
#SBATCH --error=logs/adversarial_%j.err  # 错误日志
#SBATCH --time=02:00:00                  # 执行时间限制为2小时
#SBATCH --nodes=1                        # 申请1个节点
#SBATCH --ntasks=1                       # 任务数为1
#SBATCH --cpus-per-task=8                # 每个任务使用8个CPU核心
#SBATCH --mem=32G                        # 每个任务使用32G内存
#SBATCH --partition=gpujl                # 队列名称为gpujl
#SBATCH --gres=gpu:1                     # 使用1个GPU

# ===== HUGSIM 对抗行为闭环仿真 SLURM 作业脚本 =====
# 用法: sbatch scripts/run_adversarial_slurm.sh
# 查看状态: squeue -u $USER
# 取消作业: scancel <job_id>

echo "=============================================="
echo "HUGSIM 对抗行为闭环仿真"
echo "作业ID: $SLURM_JOB_ID"
echo "节点: $SLURM_NODELIST"
echo "开始时间: $(date)"
echo "=============================================="

# 获取脚本目录和项目根目录
# 注意：SLURM会将脚本复制到临时目录执行，因此必须使用绝对路径
HUGSIM_ROOT="/home/huakanghui/code/HUGSIM"
SCRIPT_DIR="$HUGSIM_ROOT/scripts"

# 创建日志目录
mkdir -p "$HUGSIM_ROOT/logs"

# 切换到项目根目录
cd "$HUGSIM_ROOT"
echo "工作目录: $(pwd)"

# ===== 激活环境 =====
source "$SCRIPT_DIR/activate_hugsim.sh"

# 禁用输出缓冲
export PYTHONUNBUFFERED=1

echo ""
echo "GPU信息:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "  无法获取GPU信息"
echo ""

# ===== 定义配置文件 =====
# 基础配置路径
BASE_PATH="configs/sim/nuscenes_base.yaml"
CAMERA_PATH="configs/sim/nuscenes_camera.yaml"
KINEMATIC_PATH="configs/sim/kinematic.yaml"
AD_MODEL="ltf"  # 自动驾驶模型: ltf, uniad, etc.

# 要运行的场景配置文件列表
SCENARIO_FILES=(
    "workdir/configs/adversarial_scenarios/adversarial_config_nc167_singlecarback.yaml"
    "workdir/configs/adversarial_scenarios/adversarial_config_nc167_singlecarleft.yaml"
)

# ===== 运行仿真 =====
echo "开始运行闭环仿真..."
echo "共 ${#SCENARIO_FILES[@]} 个场景"
echo ""

SUCCESS_COUNT=0
FAIL_COUNT=0

for i in "${!SCENARIO_FILES[@]}"; do
    SCENARIO="${SCENARIO_FILES[$i]}"
    SCENARIO_NAME=$(basename "$SCENARIO" .yaml)
    
    echo "=============================================="
    echo "[$((i+1))/${#SCENARIO_FILES[@]}] 运行场景: $SCENARIO_NAME"
    echo "配置文件: $SCENARIO"
    echo "开始时间: $(date)"
    echo "=============================================="
    
    # 运行闭环仿真
    python workdir/adversarial_impl/run_adversarial.py \
        --scenario_path "$SCENARIO" \
        --base_path "$BASE_PATH" \
        --camera_path "$CAMERA_PATH" \
        --kinematic_path "$KINEMATIC_PATH" \
        --ad "$AD_MODEL" \
        --ad_cuda "0"
    
    # 检查运行结果
    if [ $? -eq 0 ]; then
        echo "✅ 场景 $SCENARIO_NAME 运行成功!"
        ((SUCCESS_COUNT++))
    else
        echo "❌ 场景 $SCENARIO_NAME 运行失败!"
        ((FAIL_COUNT++))
    fi
    
    echo "完成时间: $(date)"
    echo ""
done

# ===== 输出总结 =====
echo "=============================================="
echo "仿真完成!"
echo "成功: $SUCCESS_COUNT / ${#SCENARIO_FILES[@]}"
echo "失败: $FAIL_COUNT / ${#SCENARIO_FILES[@]}"
echo "结束时间: $(date)"
echo "=============================================="

# 输出结果目录
echo ""
echo "结果保存在以下目录:"
for SCENARIO in "${SCENARIO_FILES[@]}"; do
    SCENARIO_NAME=$(basename "$SCENARIO" .yaml)
    echo "  - outputs/simulation/$AD_MODEL/$SCENARIO_NAME/"
done

# 返回适当的退出码
if [ $FAIL_COUNT -gt 0 ]; then
    exit 1
else
    exit 0
fi

