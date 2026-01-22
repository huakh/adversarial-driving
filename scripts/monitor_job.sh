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
JOB_STATE=$(squeue -j ${JOB_ID} -h -o "%T" 2>/dev/null | tr -d '\n')

if [ -n "$JOB_STATE" ]; then
    case "$JOB_STATE" in
        "PENDING")
            echo "状态: 排队中"
            JOB_REASON=$(squeue -j ${JOB_ID} -h -o "%R" 2>/dev/null)
            echo "原因: ${JOB_REASON:-未知}"

            # 使用 squeue 获取优先级和分区（比 scontrol 更稳定）
            JOB_DETAIL=$(squeue -j ${JOB_ID} -h -o "%Q|%P" 2>/dev/null)
            JOB_PRIORITY=$(echo "$JOB_DETAIL" | cut -d'|' -f1)
            JOB_PARTITION=$(echo "$JOB_DETAIL" | cut -d'|' -f2)

            # 获取同分区待运行作业总数
            if [ -n "$JOB_PARTITION" ]; then
                PENDING_TOTAL=$(squeue -h -t PENDING -p "$JOB_PARTITION" 2>/dev/null | wc -l)
            else
                PENDING_TOTAL=$(squeue -h -t PENDING 2>/dev/null | wc -l)
            fi
            PENDING_TOTAL=${PENDING_TOTAL:-0}

            # 计算前方等待作业数（优先级更高的）
            if [ -n "$JOB_PRIORITY" ] && [ "$JOB_PRIORITY" != "" ]; then
                if [ -n "$JOB_PARTITION" ]; then
                    AHEAD=$(squeue -h -t PENDING -p "$JOB_PARTITION" -o "%Q %i" 2>/dev/null | awk -v my="$JOB_PRIORITY" -v me="$JOB_ID" '$2 != me && ($1+0) > (my+0) {c++} END{print c+0}')
                else
                    AHEAD=$(squeue -h -t PENDING -o "%Q %i" 2>/dev/null | awk -v my="$JOB_PRIORITY" -v me="$JOB_ID" '$2 != me && ($1+0) > (my+0) {c++} END{print c+0}')
                fi
                AHEAD=${AHEAD:-0}
                RANK=$((AHEAD + 1))

                # 判断优先级高低
                if [ "$PENDING_TOTAL" -gt 0 ]; then
                    TOP10=$(( (PENDING_TOTAL + 9) / 10 ))
                    TOP30=$(( (PENDING_TOTAL * 3 + 9) / 10 ))
                    if [ "$RANK" -le "$TOP10" ]; then
                        LEVEL="高"
                    elif [ "$RANK" -le "$TOP30" ]; then
                        LEVEL="中"
                    else
                        LEVEL="低"
                    fi
                else
                    LEVEL="未知"
                fi

                echo "分区: ${JOB_PARTITION:-全部}"
                echo "前方等待作业数: $AHEAD"
                echo "优先级: $JOB_PRIORITY (排名: $RANK/$PENDING_TOTAL, 优先级${LEVEL})"
            else
                # 兜底：即使拿不到优先级也输出基本信息
                echo "分区: ${JOB_PARTITION:-未知}"
                echo "同分区待运行作业总数: $PENDING_TOTAL"
                echo "优先级: 获取失败(Slurm响应超时)"
            fi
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
            "PENDING")
                echo "状态: 排队中"
                ;;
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
