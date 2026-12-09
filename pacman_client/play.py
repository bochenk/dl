"""
用訓練好的模型連續玩很多局，只有「打破自己在伺服器上的最高分」才上傳。
學號、暱稱、頭像、模型路徑都在 client_config.py 設定。

    python play.py          # 玩 20 局
    python play.py 100      # 玩 100 局
"""
import sys
import time
import requests
from stable_baselines3 import PPO
import client_config as cfg
from game_environment import GameEnvironment, SERVER_URL

cfg.check()
player_name, student_id = cfg.PLAYER_NAME.strip(), cfg.STUDENT_ID.strip()
games = int(sys.argv[1]) if len(sys.argv) > 1 else 20

# use_custom_obs 要和訓練時一樣（在 client_config.py 的 USE_CUSTOM_OBS 設定）
env = GameEnvironment(env_id="ALE/MsPacman-v5", use_custom_reward=False, use_custom_obs=cfg.USE_CUSTOM_OBS)
env._model = PPO.load(cfg.MODEL_PATH)

# 從伺服器排行榜找自己目前的最高分（找不到 = 還沒上榜或剛換暱稱，第一局一定上傳）
best = None
try:
    for r in requests.get(f"{SERVER_URL}/leaderboard", timeout=10).json():
        if r.get("player") == player_name:
            best = float(r["score"])
    print(f"伺服器上的最高分：{best if best is not None else '尚無紀錄'}")
except Exception as e:
    print(f"讀不到排行榜（{e}），第一局會直接上傳")

for i in range(1, games + 1):
    print(f"\n=== 第 {i}/{games} 局 ===")
    score = env.play(player_name, student_id, show_game=False,
                     avatar_path=cfg.AVATAR_PATH, min_score_to_submit=best)
    if best is None or score > best:
        best = score
    time.sleep(3)
print(f"\n玩完了，最高分：{best}")
