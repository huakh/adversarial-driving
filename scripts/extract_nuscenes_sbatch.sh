#!/bin/bash
#SBATCH --job-name=extract_nuscenes
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM

# ===== nuScenes 数据集解压 SLURM 作业脚本 =====
# 用法: sbatch scripts/extract_nuscenes_sbatch.sh
# 查看状态: squeue -u $USER
# 取消作业: scancel <job_id>
# 查看日志: tail -f extract_nuscenes_<job_id>.out

set -e

# =============================================================================
# 配置选项
# =============================================================================
# 是否在解压完成后删除原始压缩包（设为 true 节省空间，设为 false 保留）
DELETE_AFTER_EXTRACT=false

# =============================================================================
# 路径设置（使用绝对路径）
# =============================================================================
PROJECT_DIR="/home/huakanghui/code/HUGSIM"
DATA_DIR="/home/huakanghui/code/HUGSIM/assets/nuscenes"

# 切换到项目根目录（与 convert_for_gui.sh 保持一致）
cd "$PROJECT_DIR"

echo "=============================================="
echo "nuScenes 数据集解压任务"
echo "作业ID: $SLURM_JOB_ID"
echo "节点: $SLURM_NODELIST"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo "项目目录: ${PROJECT_DIR}"
echo "数据目录: ${DATA_DIR}"
echo "当前工作目录: $(pwd)"
echo "=============================================="
echo ""

# 检查数据目录是否存在
if [ ! -d "${DATA_DIR}" ]; then
    echo "错误: 数据目录不存在: ${DATA_DIR}"
    exit 1
fi

# =============================================================================
# 辅助函数：解压并可选删除
# =============================================================================
extract_and_cleanup() {
    local archive=$1
    local dest=$2
    local archive_name=$(basename "$archive")
    
    if [ -f "$archive" ]; then
        echo "[$(date +%H:%M:%S)] 解压 $archive_name ..."
        if [[ "$archive" == *.tgz ]] || [[ "$archive" == *.tar.gz ]]; then
            tar -xzf "$archive" -C "$dest"
        elif [[ "$archive" == *.zip ]]; then
            unzip -q -o "$archive" -d "$dest"
        fi
        echo "[$(date +%H:%M:%S)] $archive_name 完成"
        
        # 如果启用删除选项，则删除压缩包
        if [ "$DELETE_AFTER_EXTRACT" = true ]; then
            echo "[$(date +%H:%M:%S)] 删除 $archive_name 以节省空间..."
            rm -f "$archive"
        fi
        return 0
    else
        echo "[跳过] $archive_name 不存在"
        return 1
    fi
}

# =============================================================================
# 步骤 1: 解压元数据
# =============================================================================
echo "========== 步骤 1/3: 解压元数据 =========="
extract_and_cleanup "${DATA_DIR}/v1.0-trainval_meta.tgz" "${DATA_DIR}" || true

# =============================================================================
# 步骤 2: 解压地图
# =============================================================================
echo ""
echo "========== 步骤 2/3: 解压地图数据 =========="
extract_and_cleanup "${DATA_DIR}/nuScenes-map-expansion-v1.3.zip" "${DATA_DIR}" || true

# =============================================================================
# 步骤 3: 解压传感器数据（相机 + LiDAR）
# =============================================================================
echo ""
echo "========== 步骤 3/3: 解压传感器数据 =========="

# 解压相机数据
echo ""
echo ">>> 解压相机数据 (10个文件)..."
camera_count=0
for i in $(seq -f "%02g" 1 10); do
    if extract_and_cleanup "${DATA_DIR}/v1.0-trainval${i}_blobs_camera.tgz" "${DATA_DIR}"; then
        camera_count=$((camera_count + 1))
    fi
done
echo "[相机数据完成] 共解压 $camera_count 个文件"

# 解压 LiDAR 数据
echo ""
echo ">>> 解压 LiDAR 数据 (10个文件)..."
lidar_count=0
for i in $(seq -f "%02g" 1 10); do
    if extract_and_cleanup "${DATA_DIR}/v1.0-trainval${i}_blobs_lidar.tgz" "${DATA_DIR}"; then
        lidar_count=$((lidar_count + 1))
    fi
done
echo "[LiDAR数据完成] 共解压 $lidar_count 个文件"

# =============================================================================
# 验证解压结果
# =============================================================================
echo ""
echo "=============================================="
echo "验证解压结果..."
echo "=============================================="

check_dir() {
    local dir=$1
    local expected_subdirs=$2
    
    if [ -d "$dir" ]; then
        count=$(find "$dir" -type f 2>/dev/null | wc -l)
        subdir_count=$(ls -d "$dir"/*/ 2>/dev/null | wc -l)
        if [ "$subdir_count" -ge "$expected_subdirs" ]; then
            echo "✓ $dir (${count} 文件, ${subdir_count} 子目录)"
        else
            echo "⚠ $dir (${count} 文件, ${subdir_count}/${expected_subdirs} 子目录 - 可能不完整)"
        fi
    else
        echo "✗ $dir (缺失)"
    fi
}

check_dir "${DATA_DIR}/v1.0-trainval" 1
check_dir "${DATA_DIR}/maps" 1
check_dir "${DATA_DIR}/samples" 7    # 6 相机 + 1 LiDAR
check_dir "${DATA_DIR}/sweeps" 7     # 6 相机 + 1 LiDAR

# 详细检查 samples 和 sweeps
echo ""
echo "samples 目录内容:"
ls -la "${DATA_DIR}/samples/" 2>/dev/null || echo "  (目录不存在)"

echo ""
echo "sweeps 目录内容:"
ls -la "${DATA_DIR}/sweeps/" 2>/dev/null || echo "  (目录不存在)"

echo ""
echo "=============================================="
echo "解压完成!"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo ""
echo "下一步: 使用 ASAP 生成 12Hz 标注"
echo "  cd ${PROJECT_DIR}/ASAP"
echo "  mkdir -p data && ln -sf ${DATA_DIR} data/nuscenes"
echo "  bash scripts/ann_generator.sh 12 --ann_strategy 'interp'"
echo ""
