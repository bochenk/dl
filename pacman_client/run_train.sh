#!/bin/bash
# 在 WSL 背景啟動訓練（tmux session "train"，關掉終端機也會繼續跑）
#   bash run_train.sh [train_dqn.py 參數...]
# 看進度：tail -f logs/train_main.log   或   tmux attach -t train（離開按 Ctrl+B 再按 D）
# 停止：tmux send-keys -t train C-c   （會存檔後結束）
cd "$(dirname "$0")"
mkdir -p logs
if tmux has-session -t train 2>/dev/null; then
    echo "已經有訓練在跑（tmux session: train）"; exit 1
fi
ARGS=$(printf '%q ' "$@")
tmux new-session -d -s train "source ~/miniforge3/etc/profile.d/conda.sh && conda activate pacman && python train_dqn.py $ARGS 2>&1 | tee logs/train_main.log"
echo "訓練已啟動（tmux session: train）"
