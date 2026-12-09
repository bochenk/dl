# DL HW — 期末競賽：訓練 AI 玩 Ms. Pac-Man

程式碼都在 `pacman_client/`，所有指令都要在這個資料夾裡執行（程式會 import 同資料夾的檔案）。
排行榜：https://pacman.e806.tw（排行榜名次占助教成績 40%：第 1 名 100 分，往下遞減，最低保底 60 分）

## 環境
- 使用wsl
- 建立conda環境：WSL 裝了 Miniforge（`~/miniforge3`），環境名 `pacman`（Python 3.11，torch 2.15+cu132），設定在 `environment.yml`
  - 啟用：`conda activate pacman`；重建：`conda env create -f environment.yml`
- 套件：gymnasium、ale-py、stable-baselines3、opencv-python-headless、numpy、matplotlib、requests
- 確認 GPU：`python -c "import torch; print(torch.cuda.is_available())"`

## 檔案：哪些能改
| 檔案 | 用途 | 能不能改 |
|---|---|---|
| client_config.py | 學號、暱稱、頭像、MODEL_PATH、USE_CUSTOM_OBS | 一定要改 |
| custom_wrappers.py | CustomRewardWrapper（只影響訓練）、CustomObservationWrapper（訓練與遊玩都會套用） | 可以改 |
| custom_policy.py | CustomCNN 特徵擷取網路（use_custom_policy=True 才會用到） | 可以改 |
| example_usage.ipynb / .py | PPO 參數、訓練、接續訓練、遊玩 | 可以改 |
| play.py | 連續玩 N 局，只上傳破自己紀錄的那局 | 詢問使用者後可更改 |
| game_environment.py | 環境、錄影、HMAC 簽名、上傳 | **不要改**（改了上傳會失敗） |

- `game_environment.py` 已換成助教後來發的新版（gzip 上傳、邊玩邊錄影、一局最多 216000 幀）。zip 裡的舊版留在 `game_environment.py.old_from_zip`。

## 重要限制與注意事項
- **上傳前一定先問使用者**：訓練、評估都在本地跑；任何會把成績/錄影送到排行榜伺服器的動作（`play.py`、`env.play()` 等）執行前都要先取得使用者同意。
- 上傳的分數一定是**原始遊戲分數**，自訂獎勵只是用來幫助模型學習。
- 有用 use_custom_obs 訓練的話，client_config.py 的 USE_CUSTOM_OBS 也要設 True；改觀察處理時要同步修改 `observation_space`。
- 改了網路架構或觀察處理，就要用 `force_train=True` 從頭訓練；`continue_from` 必須用同樣的設定。
- 模型存在 `models/MsPacman-v5.zip`，錄影存在 `recordings/`。
- 伺服器會逐幀檢查錄影；同一個學號兩次上傳至少間隔 5 秒。
- 環境是 `ALE/MsPacman-v5`（frameskip=4、有 sticky actions），原始觀察是 210×160×3 的 RGB，**沒有 frame stack**；遊玩時用 `deterministic=False`。
- 訓練：不一定使用PPO，可以使用其他模型或演算法訓練(沒有說明禁止的地方都能改)
  - 換成非 PPO 的演算法時，`play.py` 寫死的 `PPO.load(...)` 要改成對應的類別（改 play.py 前要先詢問使用者）；`env.train()` 可直接傳入 DQN、A2C 等 SB3 演算法，不用改。

## 目前方案：RAM + DQN（`pacman_client/train_dqn.py`）
- 觀察（`custom_wrappers.py`）：Dict{image 灰階 1×84×84, ram 182 維特徵：位置、速度、往前 4/8 步預測、鬼可吃、距離、大力丸計時、原始 RAM}。`USE_CUSTOM_OBS=True`。
- RAM 位址已驗證：小精靈 (10,16)、鬼 (6,12)(7,13)(8,14)(9,15)、水果 (11,17)；像素 x=ram-8、y=ram+6；`ram[1..4]` bit7=鬼可吃；`ram[116]`=大力丸倒數。
- 獎勵：log 壓縮分數（豆子=+1）、連續 50 步沒得分後每步 -0.1、掉命 -10。
- 網路 `RamImageExtractor`（CNN+MLP），`MultiInputPolicy`；`game_environment.train()` 寫死 CnnPolicy 不能用，所以自己建 DQN。
- Replay buffer 放 GPU（`gpu_buffer.py`），auto 用滿 VRAM（約 30 萬筆）；子行程用 fork（forkserver 會吃光 7GB RAM）。
- 預設 batch 2048、grad-steps 1（使用者指定 batch 2048）。目前跑法：`--n-envs 6 --train-freq 3 --no-temp-guard` → 約 440 步/秒、主機 CPU 約 10%（實測 CPU Package 約 42~46°C）。
- **CPU 溫度不能超過 80°C**：`tools/LibreHardwareMonitor`（管理員執行 + Remote Web Server port 8085）→ `temp_monitor.ps1`（Windows 背景視窗）每 2 秒讀溫度，>=78°C 對 WSL 的 train_dqn.py 送 SIGSTOP、<=70°C 送 SIGCONT，讀不到 30 秒也暫停；紀錄在 `logs/temp_guard.log`。train_dqn.py 另有 TempGuardCallback（可用 --no-temp-guard 關）。
- 啟動訓練：`bash run_train.sh --steps N`（tmux session `train`；用 nohup/setsid 會在 wsl 指令結束時被殺掉）。進度：`logs/train_main.log`。
- 本地評估：`python eval_local.py [模型] [局數]`（不上傳）。`play.py` 還是 `PPO.load`，上傳前要改（先問使用者）。

