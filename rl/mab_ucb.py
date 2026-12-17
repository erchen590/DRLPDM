from typing import List, Dict, Callable
import math
import numpy as np


class MABUCB:
    """
    多臂赌博机 + 任务感知方差缩放的 UCB。
    每个“臂”对应一个剪枝率。
    """

    def __init__(
        self,
        arms: List[float],
        task_variance_prior: float = 0.1,
    ):
        self.arms = arms
        self.n_arms = len(arms)
        self.counts = np.zeros(self.n_arms, dtype=np.int32)
        self.rewards_sum = np.zeros(self.n_arms, dtype=np.float32)
        self.rewards_hist: List[List[float]] = [[] for _ in range(self.n_arms)]
        self.total_pulls = 0
        self.task_variance_prior = task_variance_prior
        self.task_variance: float = task_variance_prior

    def update_task_variance(self):
        """
        根据奖励历史更新任务方差，用于缩放探索强度。
        """
        all_rewards = [r for hist in self.rewards_hist for r in hist]
        if len(all_rewards) < 2:
            return
        self.task_variance = float(np.var(all_rewards))

    def select_arm(self) -> int:
        """
        使用 UCB1 公式 + 任务方差缩放因子的探索项。
        """
        for i in range(self.n_arms):
            if self.counts[i] == 0:
                return i

        self.total_pulls += 1
        ucb_values = np.zeros(self.n_arms, dtype=np.float32)
        self.update_task_variance()
        # 避免方差太小导致探索项几乎为 0
        variance_scale = max(self.task_variance, 1e-3)

        for i in range(self.n_arms):
            mean_reward = self.rewards_sum[i] / self.counts[i]
            bonus = math.sqrt(
                2 * variance_scale * math.log(self.total_pulls) / self.counts[i]
            )
            ucb_values[i] = mean_reward + bonus

        return int(np.argmax(ucb_values))

    def update(self, arm_idx: int, reward: float):
        self.counts[arm_idx] += 1
        self.rewards_sum[arm_idx] += reward
        self.rewards_hist[arm_idx].append(reward)

    def top_k_arms(self, k: int) -> List[int]:
        """
        根据平均奖励输出 Top-K 的臂索引。
        """
        avg_rewards = np.zeros(self.n_arms, dtype=np.float32)
        for i in range(self.n_arms):
            if self.counts[i] > 0:
                avg_rewards[i] = self.rewards_sum[i] / self.counts[i]
            else:
                avg_rewards[i] = -1e9  # 从未探索过的臂设为极小
        indices = np.argsort(-avg_rewards)  # 降序
        return indices[:k].tolist()
