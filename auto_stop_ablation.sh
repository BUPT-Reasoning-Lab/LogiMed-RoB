#!/bin/bash
# 停止所有消融实验任务
# 用法: ./auto_stop_ablation.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

PID_FILE="$SCRIPT_DIR/.generate_pids_ablation.txt"

echo "=========================================="
echo "停止所有消融实验任务"
echo "=========================================="

if [ ! -f "$PID_FILE" ]; then
    echo "警告: PID文件不存在 ($PID_FILE)"
    echo "尝试通过进程名查找并终止..."
    PIDS=$(pgrep -f "generate_evidence")
    if [ -z "$PIDS" ]; then
        echo "未找到运行中的任务进程"
        exit 0
    else
        echo "找到以下进程: $PIDS"
        echo "$PIDS" | xargs kill -TERM 2>/dev/null
        sleep 2
        REMAINING=$(pgrep -f "generate_evidence")
        if [ -n "$REMAINING" ]; then
            echo "强制终止剩余进程..."
            echo "$REMAINING" | xargs kill -9 2>/dev/null
        fi
        echo "所有进程已终止"
        exit 0
    fi
fi

STOPPED=0
FAILED=0

while IFS='|' read -r pid task_type model_name mode start_time; do
    [[ -z "$pid" || "$pid" =~ ^# ]] && continue

    if ps -p "$pid" > /dev/null 2>&1; then
        echo "[$pid] 停止 $task_type 任务 ($model_name | $mode)"
        kill -TERM "$pid" 2>/dev/null
        sleep 2
        if ps -p "$pid" > /dev/null 2>&1; then
            echo "  -> 强制终止..."
            kill -9 "$pid" 2>/dev/null
            sleep 1
        fi
        if ! ps -p "$pid" > /dev/null 2>&1; then
            echo "  -> 已停止"
            ((STOPPED++))
        else
            echo "  -> 无法停止进程 $pid"
            ((FAILED++))
        fi
    else
        echo "[$pid] 已不存在 ($model_name | $mode)"
    fi
done < "$PID_FILE"

echo ""
echo "停止完成: $STOPPED 成功, $FAILED 失败"

REMAINING=$(pgrep -f "generate_evidence")
if [ -n "$REMAINING" ]; then
    echo "仍有相关进程: $REMAINING"
    echo "强制终止? (y/N)"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        echo "$REMAINING" | xargs kill -9 2>/dev/null
        echo "已强制终止"
    fi
fi

> "$PID_FILE"
echo "PID文件已清空"
