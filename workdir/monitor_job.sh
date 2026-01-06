#!/bin/bash
# HUGSIM 训练监控 - 用法: bash monitor_training.sh <JOB_ID>

JOB_ID="${1:-}"

if [ -z "$JOB_ID" ]; then
    echo "用法: bash monitor_training.sh <JOB_ID>"
    exit 1
fi

echo "=== 作业 $JOB_ID 状态 ==="
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"

# 查询作业状态
JOB_STATE=$(squeue -j ${JOB_ID} -h -o "%T" 2>/dev/null)

if [ -n "$JOB_STATE" ]; then
    case "$JOB_STATE" in
        "PENDING")
            echo "状态: 排队中"
            echo "原因: $(squeue -j ${JOB_ID} -h -o "%R" 2>/dev/null)"
            ;;
        "RUNNING")
            echo "状态: 运行中"
            echo "节点: $(squeue -j ${JOB_ID} -h -o "%N" 2>/dev/null)"
            echo "时长: $(squeue -j ${JOB_ID} -h -o "%M" 2>/dev/null)"
            ;;
        *)
            echo "状态: $JOB_STATE"
            ;;
    esac
else
    # 查询历史记录
    HIST_STATE=$(sacct -j ${JOB_ID} --format=State -n -P 2>/dev/null | head -1)
    if [ -n "$HIST_STATE" ]; then
        case "$HIST_STATE" in
            "COMPLETED")
                echo "状态: 已完成"
                ;;
            "FAILED")
                echo "状态: 失败"
                ;;
            "CANCELLED"*)
                echo "状态: 已取消"
                ;;
            *)
                echo "状态: $HIST_STATE"
                ;;
        esac
    else
        echo "状态: 未找到该作业"
    fi
fi
