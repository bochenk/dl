# MsPacman 期末競賽 client

用強化學習訓練一個會玩 Ms. Pac-Man 的模型，把成績上傳到排行榜：<https://pacman.e806.tw>

## 快速開始

1. 建議用 Python 3.10，先裝好 GPU 版 PyTorch（訓練比較快），再安裝套件：
   ```bash
   pip install -r requirements.txt
   ```
2. 打開 `client_config.py`，填上 **學號** 和 **暱稱**（頭像選填）。學號必須是修課名單上的，否則無法上傳。
3. 打開 `example_usage.ipynb`（或執行 `python example_usage.py`），依序訓練、遊玩、上傳。
4. 訓練好之後，想連續玩很多局、只上傳破紀錄的那局：
   ```bash
   python play.py 50
   ```

## 檔案說明

| 檔案 | 用途 | 要不要改 |
| --- | --- | --- |
| `client_config.py` | 學號、暱稱、頭像、模型路徑、`USE_CUSTOM_OBS` | **一定要改**（填學號、暱稱） |
| `custom_wrappers.py` | 自訂獎勵 `CustomRewardWrapper`、自訂畫面處理 `CustomObservationWrapper` | 可以改 |
| `custom_policy.py` | 自訂神經網路 `CustomCNN` | 可以改 |
| `example_usage.ipynb` / `example_usage.py` | 訓練範例：調整 PPO 參數、訓練、繼續訓練、遊玩並上傳 | 可以改（訓練參數、步數） |
| `play.py` | 載入模型連續玩 N 局，只上傳打破自己最高分的那局 | 不用改 |
| `game_environment.py` | 遊戲環境、訓練流程、錄影、簽名、上傳 | **不要改**（改了上傳會失敗） |
| `requirements.txt` | 需要的套件 | 不用改 |

訓練好的模型存在 `models/`，每局的錄影存在 `recordings/`。

## 可以修改的地方

### 1. 獎勵函數（`custom_wrappers.py` → `CustomRewardWrapper`）
- 只影響**訓練**，訓練時要設 `use_custom_reward=True`。
- 上傳的分數一定是原始遊戲分數，改獎勵不會讓分數變高，但能讓模型學得更好。
- 範例目前是：得分加倍、遊戲結束時給額外獎勵或懲罰。

### 2. 畫面處理（`custom_wrappers.py` → `CustomObservationWrapper`）
- 例如轉灰階、縮成 84x84、裁掉分數區；記得一併修改 `self.observation_space`。
- 訓練時設 `use_custom_obs=True`；**遊玩時也會套用同樣的處理**（模型才看得懂），錄影和分數仍是原始畫面。
- 用 `play.py` 時，要把 `client_config.py` 的 `USE_CUSTOM_OBS` 設成和訓練時一樣。

### 3. 神經網路（`custom_policy.py` → `CustomCNN`）
- 改卷積層、全連接層的數量和大小；訓練時加 `use_custom_policy=True` 才會用到。
- 特徵長度、policy / value head 的大小在 `model_params['policy_kwargs']` 設定：
  ```python
  model_params['policy_kwargs'] = {
      'features_extractor_kwargs': {'features_dim': 256},
      'net_arch': dict(pi=[256, 128], vf=[256, 128]),
  }
  ```
- **改了架構要重新訓練**（`force_train=True`），舊模型不能接著訓練。

### 4. 訓練參數（`example_usage` 裡的 `model_params`、`total_timesteps`）
- 學習率、`n_steps`、`batch_size`、`gamma`、`ent_coef` 等，以及訓練步數。
- `train(..., n_envs=8)` 可以同時跑多個遊戲收集經驗，加快訓練（建議設成 CPU 核心數）。
- 訓練中按 `Ctrl+C` 可以提前結束，目前的模型一樣會存檔。

## 上傳與排行榜規則

- 每次上傳都會**逐幀檢查錄影裡的分數**，和遊戲紀錄對不上就會被拒收。
- 排行榜只顯示每個人的**最佳成績**；點名字可以看最佳那局的影片。
- **改暱稱**：改 `client_config.py` 的 `PLAYER_NAME`，再上傳一局就會更新。
- **頭像**：`AVATAR_PATH` 設成圖片路徑（png / jpg / webp / gif），會自動裁成正方形、縮小後隨成績上傳；設 `None` 就用預設小鬼。
- 同一個學號兩次上傳至少要間隔 5 秒（程式會自動等）。

## 常見問題

- **出現「請先修改 client_config.py」**：學號或暱稱還沒填。
- **出現「無法開啟遊戲視窗」**：`requirements.txt` 裝的是不能開視窗的 opencv，程式會自動改成不顯示畫面，照樣玩完、上傳；想看畫面可以改裝 `opencv-python`。
- **出現「模型看到的畫面格式和訓練時不一樣」**：`use_custom_obs`（或 `USE_CUSTOM_OBS`）和訓練時不同。
- **出現「這個學號不在本課程名單上」**：檢查 `STUDENT_ID` 有沒有打錯；確定沒錯就請洽助教加入名單。
- **提交失敗**：看錯誤訊息，常見的是學號格式不對、暱稱被別人用了、上傳太頻繁。
