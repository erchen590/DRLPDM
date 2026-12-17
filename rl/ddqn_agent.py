from typing import Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from configs.config import RLDPDConfig
from .replay_buffer import ReplayBuffer


class DDQNNet(nn.Module):
    """
    三层前馈网络：
    - 输入：5 维状态（剪枝率、Δ剪枝率、性能、压缩比、进度）
    - 隐藏层：64 -> 32
    - 对第二层激活后的特征做标准化
    - 输出：2 维动作价值
    对应论文中图 3 的结构。
    """
    def __init__(self, state_dim: int, hidden_dim: int = 64, action_dim: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 32)
        self.norm2 = nn.LayerNorm(32)
        self.fc3 = nn.Linear(32, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.norm2(x)
        return self.fc3(x)


class DDQNAgent:
    """
    每个剪枝率分区一个 DDQNAgent：
    - 动作空间: {0: 减小剪枝率, 1: 增大剪枝率}
    - 搜索区间：以传入的 Top-3 剪枝率为中心，±delta（论文为 0.05），
      再与全局剪枝有效区间 [global_min, global_max] 取交：
          [local_min, local_max] = [p_i - delta, p_i + delta] ∩ [global_min, global_max]
    - 自适应步长：参考论文中的 CPG 思想，用时间+位置调节步幅。
    """

    def __init__(
        self,
        config: RLDPDConfig,
        center_rate: float,
        state_dim: int = 5,
        action_dim: int = 2,
        delta: float = 0.05,         # 每个分区的半宽
    ):
        self.config = config
        self.device = config.device

        self.center_rate = center_rate
        self.delta = delta
        self.local_min = center_rate - delta
        self.local_max = center_rate + delta

        self.online_net = DDQNNet(state_dim, hidden_dim=64, action_dim=action_dim).to(
            self.device
        )
        self.target_net = DDQNNet(state_dim, hidden_dim=64, action_dim=action_dim).to(
            self.device
        )
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=config.ddqn_lr
        )

        self.buffer = ReplayBuffer(config.ddqn_buffer_size, state_dim)
        self.gamma = config.ddqn_gamma
        self.batch_size = config.ddqn_batch_size

        # ε-贪心参数（指数衰减的 ε-贪心）
        self.epsilon_start = config.ddqn_epsilon_start
        self.epsilon_end = config.ddqn_epsilon_end
        self.epsilon_decay_steps = config.ddqn_epsilon_decay_steps
        self.epsilon = self.epsilon_start
        self.total_steps = 0

        # 自适应步长相关系数由 config 提供：
        # config.time_factor, config.region_sensitivity, config.base_step

    def _update_epsilon(self):
        """
        指数衰减的 ε-贪心策略：
            ε_t = ε_end + (ε_start - ε_end) * exp(- t / decay_steps)
        """
        self.total_steps += 1
        decay = math.exp(- self.total_steps / max(1, self.epsilon_decay_steps))
        self.epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * decay
        if self.epsilon < self.epsilon_end:
            self.epsilon = self.epsilon_end

    def select_action(self, state):
        # 每次决策前更新 ε
        self._update_epsilon()

        # ε-贪心
        if torch.rand(1).item() < self.epsilon:
            return int(torch.randint(0, 2, (1,)).item())

        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(
            0
        )
        with torch.no_grad():
            q_vals = self.online_net(state_t)
        return int(torch.argmax(q_vals, dim=-1).item())

    def adaptive_step(
        self, action: int, pruning_rate: float, step_idx: int, max_steps: int
    ) -> float:
        """
        自适应步长函数：
        - 时间因子：随训练进度衰减步长
        - 空间因子：靠近区间边缘时减小步长
        对应论文中的 CPG 风格时空调节器。
        """
        direction = 1.0 if action == 1 else -1.0  # 1: 增加剪枝率, 0: 减小

        # 时间因子：早期探索步长更大（指数衰减）
        progress = step_idx / max(1, max_steps)
        time_factor = math.exp(-self.config.time_factor * progress)

        # 空间因子：距离分区中心越远，步长越小
        mid = 0.5 * (self.local_min + self.local_max)
        dist = abs(pruning_rate - mid) / (0.5 * (self.local_max - self.local_min) + 1e-8)
        region_factor = math.exp(-self.config.region_sensitivity * dist)

        step_size = self.config.base_step * time_factor * region_factor
        new_rate = pruning_rate + direction * step_size

        new_rate = max(self.local_min, min(self.local_max, new_rate))
        return new_rate

    def push_transition(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def update(self):
        if len(self.buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size
        )
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        q_values = self.online_net(states)
        q_sa = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN 目标：
        with torch.no_grad():
            next_q_online = self.online_net(next_states)
            best_actions = torch.argmax(next_q_online, dim=1, keepdim=True)
            next_q_target = self.target_net(next_states)
            next_q = next_q_target.gather(1, best_actions).squeeze(1)
            target = rewards + self.gamma * next_q * (~dones)

        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def soft_update_target(self, tau: float = 1.0):
        """
        tau=1.0 时等价于硬同步；否则为软更新。
        上层调用里按论文的“每 N 步同步一次”来调用即可。
        """
        for target_param, online_param in zip(
            self.target_net.parameters(), self.online_net.parameters()
        ):
            target_param.data.copy_(
                tau * online_param.data + (1.0 - tau) * target_param.data
            )
