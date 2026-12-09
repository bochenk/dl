#!/bin/bash
# 在 WSL 背景啟動訓練：bash run_train.sh [train_dqn.py 參數...]
# log 寫到 logs/train_main.log；看進度：tail -f logs/train_main.log
cd "$(dirname "$0")"
source ~/miniforge3/etc/profile.d/conda.sh && conda activate pacman
mkdir -p logs
nohup python train_dqn.py "$@" > logs/train_main.log 2>&1 &
echo "訓練已啟動 PID $!"
