import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ==========================================================
#  RAM 位址（ALE MsPacman，已用畫面像素驗證過）
#  像素座標：x = ram_x - 8，y = ram_y + 6
# ==========================================================
PAC_X, PAC_Y = 10, 16
GHOST_XY = [(6, 12), (7, 13), (8, 14), (9, 15)]   # Sue(橘)、Inky(青)、Pinky(粉)、Blinky(紅)
GHOST_EDIBLE = [1, 2, 3, 4]                        # 對應鬼的 ram[i] bit7 = 1 表示變藍可吃
FRUIT_X, FRUIT_Y = 11, 17
POWER_TIMER = 116                                  # 大力丸倒數（>0 表示鬼可吃中）
DOTS_EATEN = 119
LIVES = 123

MAZE_ROWS = 172            # 畫面上方迷宮區（下方是分數/命數列）
IMG_SIZE = 84
PRED_STEPS = (4, 8)        # 往前預測幾步後的位置
TELEPORT_DIST = 16         # 一步移動超過這個距離（穿隧道 / 重生）就不算速度

# ==========================================================
#  獎勵設定（只影響訓練）
# ==========================================================
NO_SCORE_STEPS = 50        # 連續幾步沒得分就開始扣分
NO_SCORE_PENALTY = 0.1     # 超過之後每一步扣多少（吃一顆豆子 = +1）
DEATH_PENALTY = 10.0       # 每掉一條命扣多少


class CustomRewardWrapper(gym.Wrapper):
    """
    訓練用獎勵：
    - 原始分數取 log 壓縮：豆子 10 分 → +1，鬼 200~1600 分 → +2.2~+3.1，避免大分數蓋過其他訊號
    - 連續 NO_SCORE_STEPS 步沒得分，之後每一步持續扣 NO_SCORE_PENALTY，直到再得分
    - 掉命扣 DEATH_PENALTY（掉命後重新計算沒得分的步數）
    另外把原始分數記在 info["raw_score"]，方便訓練時記錄真正的遊戲分數。
    """
    def __init__(self, env):
        super().__init__(env)
        self._no_score = 0
        self._lives = None
        self._raw_score = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._no_score = 0
        self._lives = info.get("lives")
        self._raw_score = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._raw_score += reward

        shaped = float(np.log1p(reward) / np.log1p(10.0)) if reward > 0 else 0.0

        if reward > 0:
            self._no_score = 0
        else:
            self._no_score += 1
            if self._no_score > NO_SCORE_STEPS:
                shaped -= NO_SCORE_PENALTY

        lives = info.get("lives")
        if self._lives is not None and lives is not None and lives < self._lives:
            shaped -= DEATH_PENALTY
            self._no_score = 0
        self._lives = lives

        info["raw_score"] = self._raw_score
        return obs, shaped, terminated, truncated, info


class CustomObservationWrapper(gym.ObservationWrapper):
    """
    觀察 = Dict：
      "image": 灰階迷宮畫面 (1, 84, 84) uint8 —— 給 CNN 看豆子、牆壁
      "ram":   RAM 特徵向量 float32 —— 位置、速度、往前 4/8 步的預測位置、
               鬼可不可吃、距離、大力丸剩餘時間，再加上完整 128 bytes RAM
    速度與預測需要前一步的位置，所以這個 wrapper 有狀態，reset 時會清掉。
    """
    N_FEATURES = 6 + 4 * 10 + 2 + 6 + 128

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Dict({
            "image": spaces.Box(0, 255, (1, IMG_SIZE, IMG_SIZE), dtype=np.uint8),
            "ram": spaces.Box(-10.0, 10.0, (self.N_FEATURES,), dtype=np.float32),
        })
        self._prev = None
        self._vel = None

    def reset(self, **kwargs):
        self._prev = None
        self._vel = None
        return super().reset(**kwargs)

    # ---------- 工具 ----------
    def _ram(self):
        return self.env.unwrapped.ale.getRAM().astype(np.float32)

    @staticmethod
    def _positions(ram):
        """5 個物件（小精靈 + 4 隻鬼）的正規化座標，形狀 (5, 2)"""
        idx = [(PAC_X, PAC_Y)] + GHOST_XY
        xy = np.array([[ram[x] - 8.0, ram[y] + 6.0] for x, y in idx], dtype=np.float32)
        return xy / np.array([160.0, MAZE_ROWS], dtype=np.float32)

    def _update_velocity(self, pos):
        if self._prev is None:
            vel = np.zeros_like(pos)
        else:
            delta = pos - self._prev
            jump = np.abs(delta * np.array([160.0, MAZE_ROWS])) > TELEPORT_DIST
            delta[jump.any(axis=1)] = 0.0
            vel = delta if self._vel is None else 0.5 * self._vel + 0.5 * delta
        self._prev, self._vel = pos.copy(), vel
        return vel

    # ---------- 主要處理 ----------
    def observation(self, obs):
        # 畫面：裁掉下方分數列 → 灰階 → 84x84
        gray = cv2.cvtColor(obs[:MAZE_ROWS], cv2.COLOR_RGB2GRAY)
        img = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)[None]

        ram = self._ram()
        pos = self._positions(ram)
        vel = self._update_velocity(pos)
        vscale = 20.0  # 速度很小（每步約 0.01），放大到 0.1~0.3 左右

        pac, pac_v = pos[0], vel[0]
        feats = [pac, pac_v * vscale, np.clip(pac + pac_v * PRED_STEPS[0], 0, 1)]

        edible = np.array([(int(ram[i]) >> 7) & 1 for i in GHOST_EDIBLE], dtype=np.float32)
        danger_d, danger_pd, edible_d = [], [], []
        for g in range(4):
            gp, gv = pos[g + 1], vel[g + 1]
            rel = gp - pac
            dist = float(np.linalg.norm(rel))
            preds = []
            for k in PRED_STEPS:
                # 鬼和小精靈都往前推 k 步，看相對位置
                preds.append((gp + gv * k) - (pac + pac_v * k))
            feats += [rel, [dist], gv * vscale, *preds, [edible[g]]]
            pd = float(np.linalg.norm(preds[0]))
            if edible[g]:
                edible_d.append(dist)
            else:
                danger_d.append(dist)
                danger_pd.append(pd)

        fruit = np.array([ram[FRUIT_X] - 8.0, ram[FRUIT_Y] + 6.0], dtype=np.float32) / [160.0, MAZE_ROWS]
        feats.append(fruit - pac)
        feats.append([
            min(danger_d, default=2.0),        # 最近的危險鬼
            min(danger_pd, default=2.0),       # 預測 4 步後最近的危險鬼
            min(edible_d, default=2.0),        # 最近的可吃鬼
            min(ram[POWER_TIMER] / 64.0, 2.0), # 大力丸剩餘時間
            ram[LIVES] / 3.0,
            ram[DOTS_EATEN] / 255.0,
        ])
        feats.append(ram / 255.0)

        vec = np.concatenate([np.asarray(f, dtype=np.float32).ravel() for f in feats])
        return {"image": img, "ram": np.clip(vec, -10.0, 10.0).astype(np.float32)}
