import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import gymnasium as gym
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import cv2
import numpy as np
import ale_py
import requests
import time
import gzip
import hashlib
import json
import hmac
from custom_wrappers import CustomRewardWrapper, CustomObservationWrapper
from custom_policy import CustomCNN
from client_config import SERVER_URL  # 伺服器地址統一在 client_config.py 設定

gym.register_envs(ale_py)

AVATAR_SIZE = 128
MAX_AVATAR_BYTES = 2 * 1024 * 1024   # 伺服器上限
SUBMIT_INTERVAL_SEC = 5              # 伺服器規定兩次上傳至少間隔 5 秒
MAX_EPISODE_FRAMES = 216_000         # 一局最多幾幀（60 幀 = 1 秒遊戲時間；216000 幀 = 54000 步 = 30 分鐘影片）
_last_submit = 0.0


def load_avatar_png(path):
    """讀取頭像圖片，裁成正方形、縮成 128x128，回傳 PNG bytes；讀不到回傳 None（成績照樣上傳）。"""
    if not path:
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)          # 用 fromfile 才能讀中文路徑
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("不是支援的圖片格式")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        img = img[y0:y0 + side, x0:x0 + side]
        img = cv2.resize(img, (AVATAR_SIZE, AVATAR_SIZE), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        if not ok or len(buf) > MAX_AVATAR_BYTES:
            raise ValueError("轉檔失敗")
        return buf.tobytes()
    except Exception as e:
        print(f"頭像 {path} 無法使用（{e}），這次只上傳成績")
        return None


def submit_to_server(player, student_id, score, video_path, signature, game_data, avatar_path=None, _retry=True):
    """把成績、影片（和頭像）送到伺服器，成功回傳 True。"""
    global _last_submit
    wait = SUBMIT_INTERVAL_SEC - (time.monotonic() - _last_submit)
    if wait > 0:
        print(f"上傳要間隔 {SUBMIT_INTERVAL_SEC} 秒，等待 {wait:.1f} 秒...")
        time.sleep(wait)
    url = f'{SERVER_URL}/submit_score'
    avatar = load_avatar_png(avatar_path)
    # 影片先 gzip 壓縮再上傳（約小 30%），長時間的影片才不會超過上傳上限
    with open(video_path, 'rb') as video_file:
        packed = gzip.compress(video_file.read(), compresslevel=6)
    if len(packed) > 99 * 1024 * 1024:
        print(f"影片壓縮後 {len(packed) / 2**20:.0f} MB，超過上傳上限 100 MB，無法上傳，請通知助教")
        return False
    files ={'video': (os.path.basename(video_path) + '.gz', packed, 'application/gzip')}
    if avatar:
        files['avatar'] = ('avatar.png', avatar, 'image/png')
    data = {
        'player': player,
        'student_id': student_id,
        'score': score,
        'signature': signature,
        'game_data': json.dumps(game_data)
    }
    try:
        response = requests.post(url, data=data, files=files, timeout=(10, 600))
    except requests.RequestException as e:
        print("無法連接到伺服器:", e)
        return False
    finally:
        _last_submit = time.monotonic()
    try:
        message = response.json().get('message', '')
    except ValueError:
        message = response.text[:200]
    if response.status_code in (429, 503) and _retry and ("間隔" in message or "請稍後再試" in message):
        # 間隔太短（例如開了兩個程式）就等 5 秒；伺服器忙著驗證別人的影片就等 30 秒，再試一次
        wait = SUBMIT_INTERVAL_SEC if "間隔" in message else 30
        print(f"{message}，{wait} 秒後自動重試...")
        time.sleep(wait)
        return submit_to_server(player, student_id, score, video_path, signature, game_data, avatar_path, _retry=False)
    if response.status_code == 200:
        print("分數和影片提交成功！", message)
        return True
    print(f"提交失敗 (HTTP {response.status_code}):", message or '未知錯誤')
    return False


class GameEnvironment:
    def __init__(self, env_id="ALE/MsPacman-v5", use_custom_reward=False, use_custom_obs=False):
        """
        初始化遊戲環境
        Args:
            env_id: 遊戲環境ID
            use_custom_reward: 是否使用自定義獎勵（只在訓練時使用）
            use_custom_obs: 是否使用自定義觀察處理（訓練和遊玩都會套用，才能讓模型看到一樣的畫面）
        """
        # Validate environment ID
        if not isinstance(env_id, str) or not env_id.startswith("ALE/"):
            raise ValueError("Invalid environment ID. Must be a valid ALE environment.")

        self._env_id = env_id
        self._use_custom_reward = bool(use_custom_reward)
        self._use_custom_obs = bool(use_custom_obs)
        self._model = None
        self._ensure_directories()
        self._game_data = []  # 用於存儲遊戲過程中的數據
        self._secret_key = "RL_GAME_ENV_2026"  # 用於生成簽名的密鑰（必須與伺服器相同）

    @property
    def env_id(self):
        return self._env_id

    @property
    def model(self):
        return self._model

    def _ensure_directories(self):
        """確保必要的目錄存在"""
        os.makedirs("models", exist_ok=True)
        os.makedirs("recordings", exist_ok=True)

    def _validate_model_integrity(self, model_path):
        """驗證模型文件的完整性"""
        if not os.path.exists(model_path):
            return False

        try:
            with open(model_path, 'rb') as f:
                content = f.read()
            current_hash = hashlib.sha256(content).hexdigest()

            # 如果是新模型，保存其哈希值
            if not hasattr(self, '_model_hash'):
                self._model_hash = current_hash
                return True

            # 驗證模型是否被修改
            return current_hash == self._model_hash
        except Exception:
            return False

    def create_env(self, use_wrappers=True):
        """
        創建並返回一個環境
        Args:
            use_wrappers: 是否使用自定義包裝器（訓練時使用，遊玩時不使用）
        """
        try:
            env = gym.make(self._env_id, render_mode="rgb_array")
        except Exception as e:
            raise RuntimeError(f"Failed to create environment: {str(e)}")

        # 只在訓練時使用自定義包裝器
        if use_wrappers:
            if self._use_custom_reward:
                env = CustomRewardWrapper(env)
            if self._use_custom_obs:
                env = CustomObservationWrapper(env)

        return Monitor(env)

    def create_vec_env(self, n_envs=1):
        """建立訓練用的環境；n_envs > 1 時用多個 process 平行跑，可以加快訓練（建議設為 CPU 核心數）"""
        if n_envs <= 1:
            return DummyVecEnv([lambda: self.create_env(use_wrappers=True)])
        env_id, use_reward, use_obs = self._env_id, self._use_custom_reward, self._use_custom_obs

        def make():
            env = gym.make(env_id, render_mode="rgb_array")
            if use_reward:
                env = CustomRewardWrapper(env)
            if use_obs:
                env = CustomObservationWrapper(env)
            return Monitor(env)
        return SubprocVecEnv([make for _ in range(n_envs)])

    def _learn(self, **kwargs):
        """訓練；按 Ctrl+C 可以提前結束，已經學到的部分還是會存檔"""
        try:
            self._model.learn(**kwargs)
        except KeyboardInterrupt:
            print("\n訓練被中斷 (Ctrl+C)，保存目前的模型...")

    def train(self, model_class, model_params, total_timesteps=100000, force_train=False,
              continue_from=None, use_custom_policy=False, n_envs=1):
        """
        訓練模型
        Args:
            model_class: 強化學習算法類（如PPO, DQN等）
            model_params: 模型參數字典
            total_timesteps: 總訓練步數
            force_train: 是否強制重新訓練
            continue_from: 指定要繼續訓練的模型路徑，如果為None則使用默認路徑或創建新模型
            use_custom_policy: 是否使用 custom_policy.py 的 CustomCNN 當特徵擷取網路
                （其他架構設定可以放在 model_params['policy_kwargs']，例如 features_dim、net_arch）
            n_envs: 同時跑幾個遊戲來收集經驗（預設 1）
        """
        if not isinstance(total_timesteps, int) or total_timesteps <= 0:
            raise ValueError("total_timesteps must be a positive integer")

        default_model_path = f"models/{self._env_id.split('/')[-1]}.zip"
        model_path = continue_from if continue_from else default_model_path

        # 驗證模型完整性
        if os.path.exists(model_path) and not force_train:
            if not self._validate_model_integrity(model_path):
                raise ValueError("Model file has been tampered with")

            print(f"載入已存在的模型: {model_path}")
            env = self.create_vec_env(n_envs)
            self._model = model_class.load(model_path, env=env)

            if continue_from:
                print(f"繼續訓練模型...")
                self._learn(total_timesteps=total_timesteps, reset_num_timesteps=False)
                print(f"繼續訓練完成，評估模型中...")
                eval_env = self.create_env(use_wrappers=True)
                mean_reward, std_reward = evaluate_policy(self._model, eval_env, n_eval_episodes=5)
                print(f"評估結果 - 平均獎勵: {mean_reward:.2f} (+/- {std_reward:.2f})")
                self._model.save(model_path)
                print(f"更新後的模型已保存至: {model_path}")
                eval_env.close()
            return self._model

        print("開始訓練新模型...")
        env = self.create_vec_env(n_envs)

        # 複製一份，不改到呼叫者的 model_params（避免下一次訓練沿用到這次的設定）
        model_params = dict(model_params)
        policy_kwargs = dict(model_params.get('policy_kwargs') or {})
        if use_custom_policy:
            # 用 custom_policy.py 的 CustomCNN；自己在 policy_kwargs 設的 features_dim、net_arch 等都會保留
            policy_kwargs.setdefault('features_extractor_class', CustomCNN)
            policy_kwargs['features_extractor_kwargs'] = {
                'features_dim': 512, **(policy_kwargs.get('features_extractor_kwargs') or {})}
        if policy_kwargs:
            model_params['policy_kwargs'] = policy_kwargs

        self._model = model_class('CnnPolicy', env, **model_params)

        # 訓練模型
        eval_env = self.create_env(use_wrappers=True)
        self._learn(total_timesteps=total_timesteps)
        mean_reward, std_reward = evaluate_policy(self._model, eval_env, n_eval_episodes=5)
        print(f"評估結果 - 平均獎勵: {mean_reward:.2f} (+/- {std_reward:.2f})")

        # 保存模型
        self._model.save(default_model_path)
        print(f"模型已保存至: {default_model_path}")

        env.close()
        eval_env.close()
        return self._model

    def _generate_game_signature(self, total_reward, total_frames, game_data):
        """生成遊戲數據的簽名（含真實物理幀數，伺服器會用來檢查成績）"""
        data = {
            'total_reward': float(total_reward),
            'total_frames': int(total_frames),
            'game_data': game_data,
            'timestamp': int(time.time())
        }
        data_str = json.dumps(data, sort_keys=True)
        signature = hmac.new(
            self._secret_key.encode(),
            data_str.encode(),
            hashlib.sha256
        ).hexdigest()
        return signature, data

    def play(self, player_name, student_id, show_game=True, window_scale=4.0,
             avatar_path=None, min_score_to_submit=None):
        """
        使用訓練好的模型玩遊戲並提交結果
        Args:
            player_name: 玩家名稱（排行榜暱稱）
            student_id: 學號
            show_game: 是否顯示遊戲畫面，默認為True
            window_scale: 視窗縮放比例，默認為4.0
            avatar_path: 頭像圖片路徑（選填），會跟這次成績一起上傳
            min_score_to_submit: 分數要「超過」這個值才上傳（選填，None = 每局都上傳）
        Returns:
            這局的總分
        """
        # 驗證輸入參數
        if not isinstance(player_name, str) or not player_name.strip():
            raise ValueError("Invalid player name")

        if self._model is None:
            raise ValueError("請先訓練或載入模型")

        # 遊玩時：不使用自定義獎勵（分數一定是原始遊戲分數）；
        # 但如果訓練時有用自定義觀察處理，遊玩時也要套用，模型才看得懂畫面（不影響分數）
        raw_env = gym.make(self._env_id, render_mode="rgb_array", max_num_frames_per_episode=MAX_EPISODE_FRAMES)
        env = CustomObservationWrapper(raw_env) if self._use_custom_obs else raw_env
        env = Monitor(env)
        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        # 邊玩邊寫影片，不把整局畫面留在記憶體（30 分鐘的局有 5 萬多幀）
        file_prefix = f"game_{int(time.time())}"
        video = None
        step_count = 0
        self._game_data = []  # 重置遊戲數據

        while not done:
            try:
                action, _states = self._model.predict(obs, deterministic=False)
            except ValueError as e:
                env.close()
                self._discard_video(video)
                if "observation shape" in str(e):
                    hint = ("關掉" if self._use_custom_obs else "打開")
                    raise ValueError(f"模型看到的畫面格式和訓練時不一樣：請{hint} use_custom_obs"
                                     f"（play.py 是改 client_config.py 的 USE_CUSTOM_OBS）。原始錯誤：{e}") from None
                raise
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # 記錄遊戲數據
            step_data = {
                'step': step_count,
                'action': int(action),  # numpy int64 to int
                'reward': float(reward),  # numpy float32 to float
                'done': done
            }
            self._game_data.append(step_data)

            frame = raw_env.render()   # 錄影一律用原始畫面（伺服器會逐幀比對分數）
            if video is None:
                video = self._open_video(file_prefix, frame.shape[1], frame.shape[0])
            if video is not None:
                video[0].write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            total_reward += float(reward)
            step_count += 1

            if show_game:
                # 調整畫面大小
                display_frame = cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                    None,
                    fx=window_scale,
                    fy=window_scale,
                    interpolation=cv2.INTER_NEAREST
                )
                try:
                    cv2.imshow('Game', display_frame)
                    cv2.waitKey(1)
                except cv2.error:
                    # opencv-python-headless（requirements.txt 裝的版本）不能開視窗，就改成不顯示，照樣玩完、上傳
                    print("這個環境無法開啟遊戲視窗（想看畫面可以改裝 opencv-python），改成不顯示畫面繼續玩...")
                    show_game = False

        if show_game:
            cv2.destroyAllWindows()
        total_frames = raw_env.unwrapped.ale.getEpisodeFrameNumber()   # 必須在 close 之前取得
        env.close()
        print(f"遊戲結束！總分：{total_reward}（{step_count} 步）")

        if min_score_to_submit is not None and total_reward <= min_score_to_submit:
            print(f"沒有超過 {min_score_to_submit} 分，這局不上傳。")
            self._discard_video(video)
            return total_reward

        # 生成遊戲數據簽名
        signature, game_data = self._generate_game_signature(total_reward, total_frames, self._game_data)

        # 保存視頻並提交結果
        video_path = self._finish_video(video, f"score_{int(total_reward)}_{file_prefix[5:]}")
        if not video_path:
            print("由於視頻保存失敗，無法提交分數")
            return total_reward
        submit_to_server(player_name, student_id, total_reward, video_path, signature, game_data, avatar_path)
        return total_reward

    def _validate_video(self, video_path):
        """驗證視頻文件的完整性"""
        if not os.path.exists(video_path):
            return False

        try:
            cap = cv2.VideoCapture(video_path)
            try:
                return cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 1
            finally:
                cap.release()
        except Exception:
            return False

    def _open_video(self, file_prefix, width, height):
        """
        開一個錄影檔，回傳 (writer, 路徑)；開不起來回傳 None
        Args:
            file_prefix: 檔名（不含副檔名）
            width, height: 畫面大小
        """
        video_path = f'recordings/{file_prefix}.mp4'
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (width, height))
        if not out.isOpened():
            print("嘗試使用其他編碼器...")
            video_path = f'recordings/{file_prefix}.avi'
            out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'MJPG'), 30.0, (width, height))
            if not out.isOpened():
                print("無法創建視頻文件")
                return None
        return out, video_path

    def _discard_video(self, video):
        """不上傳的局：關掉錄影檔並刪除"""
        if video is None:
            return
        video[0].release()
        try:
            os.remove(video[1])
        except OSError:
            pass

    def _finish_video(self, video, file_prefix):
        """
        關閉錄影檔並改成含分數的檔名
        Returns:
            str: 視頻路徑（失敗回傳 None）
        """
        if video is None:
            print("No frames to save")
            return None
        out, tmp_path = video
        out.release()
        video_path = f"recordings/{file_prefix}{os.path.splitext(tmp_path)[1]}"
        try:
            os.replace(tmp_path, video_path)
        except OSError:
            video_path = tmp_path

        # 驗證視頻完整性
        if self._validate_video(video_path):
            print(f"視頻成功保存到: {video_path}")
            return video_path
        print("視頻保存失敗或文件損壞")
        return None
