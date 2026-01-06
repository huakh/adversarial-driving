#!/bin/bash

NAVSIM_PATH=/home/huakanghui/code/HUGSIM/ad_clients/NAVSIM
PIXI_BIN=/home/huakanghui/.pixi/bin/pixi

cd ${NAVSIM_PATH}
echo "NAVSIM 路径: ${PWD}"
echo "使用 GPU: ${1}"

# 禁用 Python stdout 缓冲，确保输出立即写入文件
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${1} ${PIXI_BIN} run python ltf_e2e.py output=$2
cd -
