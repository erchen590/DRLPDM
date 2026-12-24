"""
阶段一：MAB-UCB 粗筛 Top-K 剪枝率
"""

import os
import copy
import torch
from configs.config import RLDPDConfig
from models.transformer_loader import load_teacher_student
from models.pruning import structured_prune_model
from models.distillation import run_distillation_for_pruning_rate
from rl.mab_ucb import MABUCB
from rl.reward import compute_reward
from utils.metrics import compute_task_metric
from utils.metrics import teacher_metric_cached
from utils.logging_utils import get_logger, save_json
from data.datasets import build_dataset, build_dataloaders
from models.distillation import evaluate_student


def main():
    config = RLDPDConfig()
    from utils.seeding import set_global_seed

    set_global_seed(config.seed)
    os.makedirs(config.output_dir, exist_ok=True)
    logger = get_logger("MABStage", os.path.join(config.output_dir, "mab_stage.log"))

    logger.info(f"===> Task: {config.task_name}, type={config.task_type}")
    logger.info("===> Loading teacher & student ...")
    teacher, student_base, tokenizer = load_teacher_student(config)

    logger.info("===> Building datasets & dataloaders ...")
    train_ds, val_ds = build_dataset(config, tokenizer)
    loaders = build_dataloaders(
        train_ds=train_ds,
        val_ds=val_ds,
        batch_size=config.batch_size,
        eval_subset_size=config.eval_subset_size,
        score_subset_size=getattr(config, "score_subset_size", 0),
    )

    eval_subset_loader = loaders["eval_subset"]
    val_loader = loaders["val"]
    score_loader = loaders.get("score", val_loader)

    logger.info("===> Evaluating teacher performance on val ...")
    teacher.to(config.device)
    teacher.eval()

    teacher_eval = teacher_metric_cached(
        config, lambda: evaluate_student(teacher, val_loader, config), logger=logger
    )
    teacher_metric = teacher_eval["metric"]
    logger.info(f"Teacher metric on val: {teacher_metric:.4f}")

    from rl.baseline import compute_baseline_metric

    baseline_metric = compute_baseline_metric(
        config=config,
        teacher=teacher,
        student_base=student_base,
        train_loader=eval_subset_loader,
        eval_loader=val_loader,
        teacher_metric=teacher_metric,
        stage="mab",
        logger=logger,
    )
    logger.info(f"[MAB] baseline_metric={baseline_metric:.4f} (mode={config.baseline_mode})")

    teacher_params = sum(p.numel() for p in teacher.parameters())

    logger.info("===> Running baseline distillation (unpruned teacher, MAB stage)...")
    baseline_teacher = copy.deepcopy(teacher)
    baseline_student = copy.deepcopy(student_base)

    baseline_kd_res = run_distillation_for_pruning_rate(
        teacher=baseline_teacher,
        student=baseline_student,
        train_loader=eval_subset_loader,  # 训练用子集
        eval_loader=val_loader,           # 评估用 full val
        config=config,
        stage="mab",
    )
    logger.info(f"metric={baseline_kd_res['metric']:.4f}")


    candidate_rates = config.mab_candidate_pruning_rates
    mab = MABUCB(candidate_rates)

    logger.info(
        f"===> Start MAB search, candidates={candidate_rates}, "
        f"max_iters={config.mab_max_iters}"
    )

    for it in range(config.mab_max_iters):
        arm_idx = mab.select_arm()
        pruning_rate = candidate_rates[arm_idx]

        # 1) 剪枝 teacher（从未剪 teacher 出发）
        pruned_teacher = structured_prune_model(teacher, pruning_rate)
        pruned_params = sum(p.numel() for p in pruned_teacher.parameters())
        compression_ratio = teacher_params / pruned_params

        # 2) 克隆学生基模型
        student = copy.deepcopy(student_base)

        # 3) KD：训练用 eval_subset，评估用 full val
        kd_res = run_distillation_for_pruning_rate(
            teacher=pruned_teacher,
            student=student,
            train_loader=eval_subset_loader,
            eval_loader=score_loader,
            config=config,
            stage="mab",
        )
        student_metric = kd_res["metric"]

        reward, dbg = compute_reward(
            student_metric=student_metric,
            teacher_metric=teacher_metric,
            baseline_metric=baseline_metric,
            compression_ratio=compression_ratio,
            config=config,
        )

        mab.update(arm_idx, reward)

        logger.info(
            f"[Iter {it+1}/{config.mab_max_iters}] "
            f"rate={pruning_rate:.3f} "
            f"metric={student_metric:.4f} "
            f"reward={reward:.4f} "
            f"comp={compression_ratio:.3f} "
            f"dbg={dbg}"
        )


    top_indices = mab.top_k_arms(config.mab_top_k)
    top_rates = [candidate_rates[i] for i in top_indices]
    logger.info(f"Top-{config.mab_top_k} pruning rates (MAB stage): {top_rates}")

    save_path = os.path.join(config.output_dir, "mab_top_rates.json")
    save_json(
        {
            "top_rates": top_rates,
            "teacher_metric": teacher_metric,
            "baseline_metric": baseline_metric,
            "teacher_params": teacher_params,
        },
        save_path,
    )
    logger.info(f"Saved MAB results to {save_path}")


if __name__ == "__main__":
    main()
