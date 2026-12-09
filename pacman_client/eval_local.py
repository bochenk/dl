"""
本地評估：用和 play() 一樣的環境設定（原始分數、sticky actions、deterministic=False）
玩 N 局，只印分數，**不錄影、不上傳**。

    python eval_local.py                                   # 評估 models/MsPacman-v5.zip，10 局
    python eval_local.py models/checkpoints/xxx.zip 20     # 指定模型與局數
    python eval_local.py --all-checkpoints 5               # 每個 checkpoint 各玩 5 局
"""
import glob
import sys
import time

import ale_py
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

from custom_wrappers import CustomObservationWrapper
from game_environment import MAX_EPISODE_FRAMES

gym.register_envs(ale_py)


def evaluate(model_path, episodes=10, verbose=True):
    model = DQN.load(model_path, device="auto")
    scores, lengths = [], []
    for ep in range(episodes):
        env = CustomObservationWrapper(
            gym.make("ALE/MsPacman-v5", max_num_frames_per_episode=MAX_EPISODE_FRAMES))
        obs, _ = env.reset()
        done, score, steps, t0 = False, 0.0, 0, time.time()
        while not done:
            action, _ = model.predict(obs, deterministic=False)
            obs, r, term, trunc, _ = env.step(int(action))
            score += r
            steps += 1
            done = term or trunc
        env.close()
        scores.append(score)
        lengths.append(steps)
        if verbose:
            print(f"  第 {ep + 1}/{episodes} 局：{score:.0f} 分，{steps} 步，{time.time() - t0:.1f}s")
    s = np.array(scores)
    print(f"{model_path}: 平均 {s.mean():.0f} ± {s.std():.0f}，最高 {s.max():.0f}，最低 {s.min():.0f}，"
          f"平均長度 {np.mean(lengths):.0f} 步")
    return s


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--all-checkpoints":
        n = int(args[1]) if len(args) > 1 else 5
        for path in sorted(glob.glob("models/checkpoints/*.zip")):
            evaluate(path, n, verbose=False)
    else:
        path = args[0] if args else "models/MsPacman-v5.zip"
        n = int(args[1]) if len(args) > 1 else 10
        evaluate(path, n)
