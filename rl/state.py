import math
from configs.config import RLDPDConfig


def build_state(
    pruning_rate: float,
    pruning_rate_prev: float,
    student_metric: float,
    compression_ratio: float,
    step: int,
    max_steps: int,
    config: RLDPDConfig,
):
    """
    论文中的 5 维状态向量：
    s = [
      归一化剪枝率,
      tanh(Δ剪枝率),
      校准准确率/性能,
      log(压缩比),
      exp(-进度)
    ]
    """
    r_min = config.ddqn_min_pruning
    r_max = config.ddqn_max_pruning
    # 1) 归一化剪枝率
    norm_r = (pruning_rate - r_min) / (r_max - r_min + 1e-8)
    norm_r = max(0.0, min(1.0, norm_r))

    # 2) tanh(Δ剪枝率)
    delta_r = pruning_rate - pruning_rate_prev
    delta_r_enhanced = math.tanh(delta_r * 5.0)

    # 3) 校准性能（映射到 0.1~0.9）
    perf_calibrated = 0.1 + 0.8 * student_metric

    # 4) log(压缩比)
    log_comp = math.log(compression_ratio + 1e-8)

    # 5) 指数衰减进度
    progress = step / max(1, max_steps)
    progress_decay = math.exp(-3.0 * progress)

    return [
        norm_r,
        delta_r_enhanced,
        perf_calibrated,
        log_comp,
        progress_decay,
    ]
