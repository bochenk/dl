import torch as th
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium import spaces

"""
模型架構分成兩段：

    遊戲畫面 ──> [特徵擷取網路 CustomCNN] ──> 特徵向量（長度 features_dim）
                                              ├──> [policy head] ──> 選哪個動作
                                              └──> [value head]  ──> 這個局面值幾分

1. 特徵擷取網路：改下面的 CustomCNN，訓練時加 use_custom_policy=True 才會用到
2. features_dim、policy head / value head 的大小：在 model_params 裡設 policy_kwargs，例如

    model_params['policy_kwargs'] = {
        'features_extractor_kwargs': {'features_dim': 256},   # CustomCNN 輸出的特徵長度
        'net_arch': dict(pi=[256, 128], vf=[256, 128]),       # policy / value head 的隱藏層
    }

注意：
- 輸入已經被 SB3 除以 255（0~1），形狀是 (通道, 高, 寬)，例如原始畫面是 (3, 210, 160)
  如果在 custom_wrappers.py 改成灰階 / 縮圖，通道數和大小會自動跟著變，這裡不用改
- 改了架構就要重新訓練（force_train=True），舊模型的權重對不上新架構
"""


class CustomCNN(BaseFeaturesExtractor):
    """
    自定義CNN特徵提取器 - 學生可以修改網絡架構
    """
    def __init__(self, observation_space: spaces.Box, features_dim: int = 512):
        super().__init__(observation_space, features_dim)

        # 獲取輸入維度（通道數）
        n_input_channels = observation_space.shape[0]

        # 定義CNN網絡結構（可以增減層數、改通道數 / kernel_size / stride、加 BatchNorm、Dropout 等）
        self.cnn = nn.Sequential(
            # 第一層卷積
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),

            # 第二層卷積
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),

            # 第三層卷積
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),

            # 展平層
            nn.Flatten()
        )

        # 自動計算 CNN 輸出的特徵維度（改了上面的卷積層不用自己算）
        with th.no_grad():
            n_flatten = self.cnn(
                th.as_tensor(observation_space.sample()[None]).float()
            ).shape[1]

        # 全連接層：把 CNN 的輸出壓成長度 features_dim 的特徵向量
        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU()
        )

    def forward(self, observations: th.Tensor) -> th.Tensor:
        """
        前向傳播函數（想加 skip connection、attention 等，可以在這裡改資料流）
        Args:
            observations: 輸入的觀察值
        Returns:
            提取的特徵
        """
        return self.linear(self.cnn(observations))


class RamImageExtractor(BaseFeaturesExtractor):
    """
    給 custom_wrappers.CustomObservationWrapper 的 Dict 觀察用（搭配 MultiInputPolicy）：
      image (1,84,84) ──CNN──┐
                              ├─ concat ─> Linear ─> features_dim
      ram   (N,)      ──MLP──┘
    image 已由 SB3 除以 255；ram 特徵已在 wrapper 裡正規化。
    """
    def __init__(self, observation_space: spaces.Dict, features_dim: int = 512,
                 ram_hidden: int = 256):
        super().__init__(observation_space, features_dim)
        img_space = observation_space["image"]
        n_ram = observation_space["ram"].shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(img_space.shape[0], 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            n_flat = self.cnn(th.zeros(1, *img_space.shape)).shape[1]

        self.ram_mlp = nn.Sequential(
            nn.Linear(n_ram, ram_hidden), nn.ReLU(),
            nn.Linear(ram_hidden, ram_hidden), nn.ReLU(),
        )
        self.linear = nn.Sequential(nn.Linear(n_flat + ram_hidden, features_dim), nn.ReLU())

    def forward(self, observations) -> th.Tensor:
        img = self.cnn(observations["image"])
        ram = self.ram_mlp(observations["ram"])
        return self.linear(th.cat([img, ram], dim=1))
