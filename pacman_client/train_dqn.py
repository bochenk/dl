"""
RAM + 畫面 的 DQN 訓練（不會上傳任何東西）。

    python train_dqn.py                         # 從頭訓練 10M 步
    python train_dqn.py --steps 200000          # 短跑測試
    python train_dqn.py --continue models/MsPacman-v5.zip --steps 5000000

- 觀察：custom_wrappers.CustomObservationWrapper（Dict: image + ram 特徵）
- 獎勵：custom_wrappers.CustomRewardWrapper（log 分數、50 步沒得分持續扣分、掉命扣分）
- 網路：custom_policy.RamImageExtractor + MultiInputPolicy
- 模型存到 models/MsPacman-v5.zip，checkpoint 存到 models/checkpoints/
- TensorBoard：tensorboard --logdir logs/   （rollout/raw_score 是真正的遊戲分數）
注意：game_environment.train() 寫死 CnnPolicy，Dict 觀察不能用，所以這裡自己建模型，
      但環境仍然用 GameEnvironment.create_vec_env 建，與遊玩時的 wrapper 一致。
"""
import argparse
import os
import time
from collections import deque

import numpy as np
import torch as th
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.vec_env import SubprocVecEnv

from game_environment import GameEnvironment
from custom_policy import RamImageExtractor
from gpu_buffer import GpuDictReplayBuffer, auto_buffer_size, bytes_per_transition

MODEL_PATH = "models/MsPacman-v5.zip"


class RawScoreCallback(BaseCallback):
    """每局結束時把原始遊戲分數記到 TensorBoard（rollout/raw_score）"""
    def __init__(self, window=100):
        super().__init__()
        self.scores = deque(maxlen=window)
        self.best = -np.inf

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and "raw_score" in info:
                s = info["raw_score"]
                self.scores.append(s)
                self.best = max(self.best, s)
                self.logger.record("rollout/raw_score", float(np.mean(self.scores)))
                self.logger.record("rollout/raw_score_max", float(self.best))
        return True


class TempGuardCallback(BaseCallback):
    """
    CPU 溫度保護：讀 temp_monitor.ps1 寫的 logs/cpu_temp.txt（「溫度 unix時間」）。
    溫度 >= max_temp 就暫停訓練（環境與 GPU 都停），降到 <= resume_temp 再繼續。
    讀不到或資料超過 stale_sec 秒沒更新，也當作危險而暫停（fail-safe）。
    """
    def __init__(self, path, max_temp=78.0, resume_temp=70.0, stale_sec=30, check_every=200):
        super().__init__()
        self.path, self.max_temp, self.resume_temp = path, max_temp, resume_temp
        self.stale_sec, self.check_every = stale_sec, check_every
        self.paused_sec = 0.0

    def _read(self):
        try:
            t, ts = open(self.path).read().split()
            if time.time() - float(ts) > self.stale_sec:
                return None
            return float(t)
        except (OSError, ValueError):
            return None

    def _on_step(self) -> bool:
        if self.n_calls % self.check_every:
            return True
        t = self._read()
        if t is not None and t < self.max_temp:
            self.logger.record("system/cpu_temp", t)
            return True
        reason = f"CPU {t:.0f}°C >= {self.max_temp:.0f}°C" if t is not None else "讀不到 CPU 溫度（temp_monitor.ps1 有在跑嗎？）"
        print(f"\n[溫度保護] {reason}，暫停訓練，等降到 {self.resume_temp:.0f}°C 以下...", flush=True)
        start = time.time()
        while True:
            time.sleep(5)
            t = self._read()
            if t is not None and t <= self.resume_temp:
                break
        self.paused_sec += time.time() - start
        self.logger.record("system/paused_sec", self.paused_sec)
        print(f"[溫度保護] 已降到 {t:.0f}°C，暫停 {time.time() - start:.0f} 秒，繼續訓練", flush=True)
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=10_000_000)
    p.add_argument("--n-envs", type=int, default=16, help="平行環境數（CPU 16 核）")
    p.add_argument("--buffer", default="auto", help="replay buffer 筆數；auto = 用滿剩餘 VRAM（buffer 放在 GPU）")
    p.add_argument("--reserve-gb", type=float, default=1.5, help="auto 時保留多少 VRAM 給網路訓練")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--grad-steps", type=int, default=1, help="每次 vec step（n_envs 筆經驗）做幾次梯度更新")
    p.add_argument("--train-freq", type=int, default=1, help="每幾次 vec step 訓練一次（環境少時調大，維持更新比例）")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--continue", dest="cont", default=None, help="接續訓練的模型路徑")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-temp", type=float, default=78.0, help="CPU 溫度達到就暫停訓練（°C）")
    p.add_argument("--resume-temp", type=float, default=70.0, help="降到這個溫度再繼續（°C）")
    p.add_argument("--temp-file", default="logs/cpu_temp.txt", help="temp_monitor.ps1 寫的溫度檔")
    p.add_argument("--no-temp-guard", action="store_true", help="關掉溫度保護")
    args = p.parse_args()

    os.makedirs("models/checkpoints", exist_ok=True)
    th.backends.cudnn.benchmark = True
    th.backends.cuda.matmul.allow_tf32 = True
    th.backends.cudnn.allow_tf32 = True

    game = GameEnvironment(env_id="ALE/MsPacman-v5", use_custom_reward=True, use_custom_obs=True)
    # 和 game.create_vec_env 一樣的 wrapper（Reward → Obs → Monitor），但用 fork 建子行程：
    # 預設的 forkserver 會讓每個子行程各自載入一份 torch（16 個就吃掉 ~5GB RAM）
    # 必須在任何 CUDA 初始化之前 fork
    env = SubprocVecEnv([lambda: game.create_env(use_wrappers=True)] * args.n_envs, start_method="fork")
    if args.buffer == "auto":
        buffer_size = auto_buffer_size(env.observation_space, args.reserve_gb)
    else:
        buffer_size = int(args.buffer)
    gb = buffer_size * bytes_per_transition(env.observation_space) / 1024 ** 3
    print(f"replay buffer：{buffer_size:,} 筆（GPU 上約 {gb:.1f} GB）")
    gpu_buffer = dict(replay_buffer_class=GpuDictReplayBuffer)

    if args.cont:
        print(f"接續訓練：{args.cont}")
        model = DQN.load(args.cont, env=env, buffer_size=buffer_size, batch_size=args.batch,
                         gradient_steps=args.grad_steps, train_freq=args.train_freq, **gpu_buffer)
        reset = False
    else:
        model = DQN(
            "MultiInputPolicy", env,
            learning_rate=args.lr,
            buffer_size=buffer_size,
            learning_starts=50_000,
            batch_size=args.batch,
            gamma=0.99,
            train_freq=args.train_freq,  # 每 train_freq 次 vec step（= n_envs×train_freq 筆經驗）訓練一次
            gradient_steps=args.grad_steps,
            target_update_interval=10_000,
            exploration_fraction=0.1,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.01,
            max_grad_norm=10,
            **gpu_buffer,
            policy_kwargs=dict(
                features_extractor_class=RamImageExtractor,
                features_extractor_kwargs=dict(features_dim=512),
                net_arch=[256],
            ),
            tensorboard_log="logs/",
            seed=args.seed,
            verbose=1,
        )
        reset = True

    callbacks = CallbackList([
        RawScoreCallback(),
        *([] if args.no_temp_guard else
          [TempGuardCallback(args.temp_file, args.max_temp, args.resume_temp)]),
        CheckpointCallback(save_freq=max(500_000 // args.n_envs, 1),
                           save_path="models/checkpoints", name_prefix="dqn_ram"),
    ])
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks,
                    reset_num_timesteps=reset, tb_log_name="dqn_ram", progress_bar=True)
    except KeyboardInterrupt:
        print("\n訓練被中斷 (Ctrl+C)，保存目前的模型...")

    model.save(MODEL_PATH)
    print(f"模型已保存至 {MODEL_PATH}")
    env.close()


if __name__ == "__main__":
    main()
