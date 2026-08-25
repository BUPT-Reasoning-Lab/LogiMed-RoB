#!/bin/bash
# 消融实验：cot / agent / cot+agent 三种模式批量检查（仅证据结果）
# 用法:
#   ./auto_check_ablation.sh                    # 三种模式全检查
#   ./auto_check_ablation.sh cot agent          # 只检查指定模式

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

PID_FILE="$SCRIPT_DIR/.check_pids_ablation.txt"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"
> "$PID_FILE"

# 模式列表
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
echo "消融实验批量检查（仅证据结果）"
echo "模型: ${MODELS[*]}"
echo "模式: ${MODES[*]}"
echo "=========================================="
echo ""

for mode in "${MODES[@]}"; do
    echo "===== 模式: $mode ====="
    for model in "${MODELS[@]}"; do
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] $model | $mode"

        safe_model_name=$(echo "$model" | sed 's/[\/\\]/_/g')

        echo "  -> 证据结果检查..."
        nohup uv run python evaluate/check_evidence_result.py --model-name "$model" --mode "$mode" --delete-invalid \
            > "$LOG_DIR/check_evidence_${safe_model_name}_${mode}.log" 2>&1 &
        CHECK_PID=$!
        echo "$CHECK_PID|check_evidence|$model|$mode|$(date '+%Y-%m-%d %H:%M:%S')" >> "$PID_FILE"
        echo "    PID: $CHECK_PID"

        echo ""
        sleep 3
    done
done

echo "=========================================="
echo "所有消融检查任务已启动！"
echo "PID 文件: $PID_FILE"
echo "监控: tail -f $LOG_DIR/check_evidence_*.log"
echo "停止: pkill -f 'check_evidence_result'"
