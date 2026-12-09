"""
放在 GPU 記憶體裡的 Dict replay buffer（給 DQN + MultiInputPolicy 用）。

SB3 預設的 DictReplayBuffer 存在 CPU numpy，每次抽樣都要搬到 GPU，
batch 一大 CPU 就成了瓶頸、GPU 閒著。這裡全部存成 CUDA tensor：
- image 用 uint8、ram 特徵用 float16，省 VRAM
- 抽樣直接在 GPU 上 randint + 索引
- buffer_size="auto" 時依剩餘 VRAM 自動決定容量（保留 reserve_gb 給網路訓練）
"""
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.buffers import BaseBuffer, DictReplayBuffer
from stable_baselines3.common.type_aliases import DictReplayBufferSamples

_DTYPES = {np.dtype(np.uint8): th.uint8}


def _store_dtype(space):
    return _DTYPES.get(np.dtype(space.dtype), th.float16)


def bytes_per_transition(observation_space: spaces.Dict) -> int:
    total = 0
    for space in observation_space.spaces.values():
        item = 1 if _store_dtype(space) == th.uint8 else 2
        total += 2 * int(np.prod(space.shape)) * item   # obs + next_obs
    return total + 8 + 4 + 4 + 4                        # action, reward, done, timeout


def auto_buffer_size(observation_space: spaces.Dict, reserve_gb: float = 1.5) -> int:
    free, _ = th.cuda.mem_get_info()
    usable = max(free - reserve_gb * 1024 ** 3, 0)
    return int(usable // bytes_per_transition(observation_space))


class GpuDictReplayBuffer(DictReplayBuffer):
    def __init__(self, buffer_size, observation_space, action_space, device="auto", n_envs=1,
                 optimize_memory_usage=False, handle_timeout_termination=True):
        # 不呼叫 DictReplayBuffer.__init__（它會在 CPU 配置整個 numpy buffer）
        BaseBuffer.__init__(self, buffer_size, observation_space, action_space, device, n_envs=n_envs)
        assert isinstance(observation_space, spaces.Dict)
        assert not optimize_memory_usage, "GPU buffer 不支援 optimize_memory_usage"
        self.buffer_size = max(buffer_size // n_envs, 1)
        self.optimize_memory_usage = False
        self.handle_timeout_termination = handle_timeout_termination
        dev = self.device

        def alloc(shape, dtype):
            return th.zeros((self.buffer_size, n_envs, *shape), dtype=dtype, device=dev)

        self.observations = {k: alloc(s.shape, _store_dtype(s)) for k, s in observation_space.spaces.items()}
        self.next_observations = {k: alloc(s.shape, _store_dtype(s)) for k, s in observation_space.spaces.items()}
        self.actions = alloc((self.action_dim,), th.long)
        self.rewards = alloc((), th.float32)
        self.dones = alloc((), th.float32)
        self.timeouts = alloc((), th.float32)

    def _t(self, x, dtype):
        return th.as_tensor(np.asarray(x), device=self.device).to(dtype)

    def add(self, obs, next_obs, action, reward, done, infos):
        p = self.pos
        for k in self.observations:
            shape = (self.n_envs, *self.obs_shape[k])
            self.observations[k][p] = self._t(obs[k], self.observations[k].dtype).reshape(shape)
            self.next_observations[k][p] = self._t(next_obs[k], self.next_observations[k].dtype).reshape(shape)
        self.actions[p] = self._t(action, th.long).reshape((self.n_envs, self.action_dim))
        self.rewards[p] = self._t(reward, th.float32)
        self.dones[p] = self._t(done, th.float32)
        if self.handle_timeout_termination:
            self.timeouts[p] = self._t([info.get("TimeLimit.truncated", False) for info in infos], th.float32)
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def size(self) -> int:
        return self.buffer_size if self.full else self.pos

    def sample(self, batch_size, env=None):
        upper = self.size()
        bi = th.randint(0, upper, (batch_size,), device=self.device)
        ei = th.randint(0, self.n_envs, (batch_size,), device=self.device)
        return DictReplayBufferSamples(
            observations={k: v[bi, ei] for k, v in self.observations.items()},
            actions=self.actions[bi, ei],
            next_observations={k: v[bi, ei] for k, v in self.next_observations.items()},
            dones=(self.dones[bi, ei] * (1 - self.timeouts[bi, ei])).reshape(-1, 1),
            rewards=self.rewards[bi, ei].reshape(-1, 1),
        )
