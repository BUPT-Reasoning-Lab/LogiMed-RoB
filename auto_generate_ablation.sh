#!/bin/bash
# 消融实验：cot / agent / cot+agent 三种模式批量生成（仅证据提取）
# 用法:
#   ./auto_generate_ablation.sh                    # 三种模式全跑
#   ./auto_generate_ablation.sh cot agent          # 只跑指定模式
#   WORKER=4 ./auto_generate_ablation.sh           # 指定线程数

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

PID_FILE="$SCRIPT_DIR/.generate_pids_ablation.txt"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"
> "$PID_FILE"

WORKER=${WORKER:-8}

# 模式列表：cot / agent / cot_agent
if [ $# -gt 0 ]; then
    MODES=("$@")
else
    MODES=("cot" "agent" "cot_agent")
fi

# 模型列表
MODELS_FILE="$SCRIPT_DIR/models.txt"
if [ -f "$MODELS_FILE" ]; then
    echo "从文件读取模型列表: $MODELS_FILE"
    MODELS=()
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]] && continue
        [[ -n "$line" ]] && MODELS+=("$line")
    done < "$MODELS_FILE"
    echo "读取到 ${#MODELS[@]} 个模型"
else
    echo "模型列表文件不存在，退出"
    exit 1
fi

echo "=========================================="
echo "消融实验批量生成（仅证据提取）"
echo "模型: ${MODELS[*]}"
echo "模式: ${MODES[*]}"
echo "Worker: $WORKER"
echo "=========================================="
echo ""

for mode in "${MODES[@]}"; do
    echo "===== 模式: $mode ====="
    for model in "${MODELS[@]}"; do
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] $model | $mode"

        safe_model_name=$(echo "$model" | sed 's/[\/\\]/_/g')

        # 证据提取
        echo "  -> 证据提取..."
        nohup uv run python evaluate/generate_evidence.py --model-name "$model" --mode "$mode" --max-workers "$WORKER" \
            > "$LOG_DIR/evidence_${safe_model_name}_${mode}.log" 2>&1 &
        EVIDENCE_PID=$!
        echo "$EVIDENCE_PID|evidence|$model|$mode|$(date '+%Y-%m-%d %H:%M:%S')" >> "$PID_FILE"
        echo "    PID: $EVIDENCE_PID"

        echo ""
        sleep 3
    done
done

echo "=========================================="
echo "所有消融证据提取任务已启动！"
echo "PID 文件: $PID_FILE"
echo "监控: tail -f $LOG_DIR/*.log"
echo "停止: ./auto_stop_ablation.sh"
