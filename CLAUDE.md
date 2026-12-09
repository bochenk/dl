# DL HW — 期末競賽：訓練 AI 玩 Ms. Pac-Man

程式碼都在 `pacman_client/`，所有指令都要在這個資料夾裡執行（程式會 import 同資料夾的檔案）。
排行榜：https://pacman.e806.tw（排行榜名次占助教成績 40%：第 1 名 100 分，往下遞減，最低保底 60 分）

## 環境
- Python 3.10、GPU 版 PyTorch（`pip install torch --index-url https://download.pytorch.org/whl/cu121`），接著 `pip install -r requirements.txt`
- 套件：gymnasium、ale-py、stable-baselines3、opencv-python-headless、numpy、matplotlib、requests
- 確認 GPU：`python -c "import torch; print(torch.cuda.is_available())"`

## 檔案：哪些能改
| 檔案 | 用途 | 能不能改 |
|---|---|---|
| client_config.py | 學號、暱稱、頭像、MODEL_PATH、USE_CUSTOM_OBS | 一定要改 |
| custom_wrappers.py | CustomRewardWrapper（只影響訓練）、CustomObservationWrapper（訓練與遊玩都會套用） | 可以改 |
| custom_policy.py | CustomCNN 特徵擷取網路（use_custom_policy=True 才會用到） | 可以改 |
| example_usage.ipynb / .py | PPO 參數、訓練、接續訓練、遊玩 | 可以改 |
| play.py | 連續玩 N 局，只上傳破自己紀錄的那局 | 不用改 |
| game_environment.py | 環境、錄影、HMAC 簽名、上傳 | **不要改**（改了上傳會失敗） |

- `game_environment.py` 已換成助教後來發的新版（gzip 上傳、邊玩邊錄影、一局最多 216000 幀）。zip 裡的舊版留在 `game_environment.py.old_from_zip`。

## 重要限制與注意事項
- 上傳的分數一定是**原始遊戲分數**，自訂獎勵只是用來幫助模型學習。
- 有用 use_custom_obs 訓練的話，client_config.py 的 USE_CUSTOM_OBS 也要設 True；改觀察處理時要同步修改 `observation_space`。
- 改了網路架構或觀察處理，就要用 `force_train=True` 從頭訓練；`continue_from` 必須用同樣的設定。
- 模型存在 `models/MsPacman-v5.zip`，錄影存在 `recordings/`。
- 伺服器會逐幀檢查錄影；同一個學號兩次上傳至少間隔 5 秒。
- 環境是 `ALE/MsPacman-v5`（frameskip=4、有 sticky actions），原始觀察是 210×160×3 的 RGB，**沒有 frame stack**；遊玩時用 `deterministic=False`。
- 訓練入口：`env.train(PPO, params, total_timesteps=..., n_envs=..., force_train=..., use_custom_policy=..., continue_from=...)`

## 建議流程
1. 先填好 client_config.py，用預設設定訓練一小段並上傳一局，確認整個流程能跑通。
2. 拉長 total_timesteps（至少數十萬步起跳），把 n_envs 設成 CPU 核心數。
3. 一次只改一個地方（獎勵 / 畫面 / 網路 / 參數），並記錄每次的分數。
4. 好的模型先備份，再用 `python play.py 50` 多玩幾局，挑最高分上傳。
