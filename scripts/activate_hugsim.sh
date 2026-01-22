#!/bin/bash
# HUGSIM 环境激活脚本

# 自动检测项目根目录
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HUGSIM_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

# 设置 CUDA 环境
export PATH="/usr/local/cuda-11.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH"
export CUDA_HOME="/usr/local/cuda-11.8"

# 设置 Python 环境 - 将 pixi Python 放在 PATH 最前面
export PATH="$HUGSIM_ROOT/.pixi/envs/default/bin:$PATH"
export PYTHONPATH="$HUGSIM_ROOT:$PYTHONPATH"

echo "✅ HUGSIM 环境已激活!"
echo "   Python: $(which python)"
echo "   Python版本: $(python --version)"
echo "   CUDA: $CUDA_HOME"
echo ""
echo "使用方法:"
echo "   python train.py ...         # 运行训练"
echo "   python train_ground.py ...  # 训练地面模型"
