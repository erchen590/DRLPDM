"""
LLM-Pruner style: 渐进式剪枝 + 知识蒸馏恢复
"""

import torch
import copy
from models.pruning import structured_prune_model
from models.distillation import run_distillation_for_pruning_rate


def llmpruner_like_progressive_kd(
        teacher,
        student,
        train_loader,
        eval_loader,
        config,
        final_pruning_rate=0.7,
        steps=4,
):
    """
    渐进式剪枝 + KD 恢复
    分多步剪枝，每步后做 KD 恢复
    """
    device = config.device

    # 计算每步剪枝率
    step_rates = []
    for i in range(1, steps + 1):
        rate = final_pruning_rate * (i / steps)
        step_rates.append(rate)

    print(f"[LLM-Pruner] Progressive pruning: {step_rates}")

    current_student = copy.deepcopy(student)

    # 每步的 KD 步数（平均分配）
    total_kd_steps = getattr(config, "final_kd_max_steps", 2000)
    kd_per_step = total_kd_steps // steps

    for step_idx, rate in enumerate(step_rates):
        print(f"[LLM-Pruner] Step {step_idx + 1}/{steps}: pruning to {rate:.2f}")

        # 从原始 student 重新剪枝（不是累积剪枝）
        current_student = structured_prune_model(copy.deepcopy(student), rate)
        current_student = current_student.to(device)

        # 临时修改 config 的 KD 步数
        orig_steps = getattr(config, "final_kd_max_steps", 2000)
        config.final_kd_max_steps = kd_per_step

        # KD 恢复
        kd_res = run_distillation_for_pruning_rate(
            teacher=teacher,
            student=current_student,
            train_loader=train_loader,
            eval_loader=eval_loader,
            config=config,
            stage="final",
        )

        config.final_kd_max_steps = orig_steps

        print(f"[LLM-Pruner] Step {step_idx + 1} done: metric={kd_res['metric']:.4f}")

    return kd_res
