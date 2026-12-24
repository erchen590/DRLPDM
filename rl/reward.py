# rl_dpd/rl/reward.py
from typing import Tuple

from configs.config import RLDPDConfig


def compute_reward(
    student_metric: float,
    teacher_metric: float,
    baseline_metric: float,
    compression_ratio: float,
    config: RLDPDConfig,
) -> Tuple[float, dict]:
    """
    奖励函数：

        R = α * perf_term + β * comp_gain_eff

    其中：
      - perf_term：学生性能相对 baseline / teacher 的归一化，可正可负；
      - comp_gain_eff：仅在 perf_term > 0 时才生效的压缩奖励，
                       perf 越高，压缩带来的奖励越大。

    消融模式 no_baseline 会把 config.reward_use_baseline_norm 置为 False：
    此时不做 baseline 归一化，性能项直接使用学生的原始指标，
    压缩奖励也不再随性能缩放。
    """

    # ===== 1) 性能项：相对 baseline / teacher 的归一化，可正可负 =====
    use_baseline_norm = bool(getattr(config, "reward_use_baseline_norm", True))

    if not use_baseline_norm:
        # 无 baseline 归一化：以学生绝对性能作为性能项（截断到 [0, 1]）。
        perf_term = float(student_metric)
        perf_term = max(0.0, min(1.0, perf_term))
    else:
        if teacher_metric <= baseline_metric + 1e-8:
            denom = max(1e-8, 1.0 - baseline_metric)
        else:
            denom = max(1e-8, teacher_metric - baseline_metric)

        perf_term = (student_metric - baseline_metric) / denom
        perf_term = max(-1.0, min(1.0, perf_term))

    # ===== 2) 压缩项：compression_ratio = size_teacher / size_pruned_teacher =====
    # >1 表示有压缩；<1 属于异常情况，强行惩罚。
    comp_gain = compression_ratio - 1.0
    if compression_ratio < 1.0:
        comp_gain = -1.0

    # 仅在 perf_term > 0 时给压缩奖励；perf_term <= 0 时，压缩收益不计入奖励。
    if perf_term <= 0.0:
        comp_gain_eff = 0.0
    else:
        comp_gain_eff = comp_gain * perf_term

    # ===== 3) 最终奖励：只由性能和有效压缩项决定 =====
    reward = (
        config.alpha_perf * perf_term
        + config.beta_comp * comp_gain_eff
    )

    debug_info = {
        "perf_term": perf_term,
        "comp_gain": comp_gain,          # 原始压缩增益
        "comp_gain_eff": comp_gain_eff,  # 实际参与奖励的压缩增益
        "baseline_norm": use_baseline_norm,
        "reward": reward,
    }

    return reward, debug_info
