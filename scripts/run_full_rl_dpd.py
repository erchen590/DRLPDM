"""
Run the complete RL-DPD pipeline:
1) MAB 粗筛 Top-K 剪枝率
2) DDQN 精细搜索最优剪枝率
3) 使用最优剪枝率剪枝 Teacher 并在完整训练集上做最终蒸馏
4) 保存最终学生模型

Ablation 支持：
- fixed_0_5: 跳过 MAB/DDQN，直接用 pruning_rate=0.5 做最终蒸馏
- mab_only : 只跑 MAB，跳过 DDQN，用 MAB Top-1 rate 做最终蒸馏
- beta0 / no_baseline: 仍然跑完整流程（只是 reward 不同）
"""

import os
import copy
import time

from configs.config import RLDPDConfig
from models.transformer_loader import load_teacher_student
from models.pruning import structured_prune_model
from models.distillation import run_distillation_for_pruning_rate
from data.datasets import build_dataset, build_dataloaders
from utils.logging_utils import get_logger, load_json, save_json
from utils.seeding import set_global_seed

from scripts import run_mab_stage, run_ddqn_stage


def main():
    config = RLDPDConfig()
    os.makedirs(config.output_dir, exist_ok=True)

    # Fix all RNGs up front so MAB candidate evaluation, DDQN exploration and
    # the final distillation are reproducible and mutually comparable across
    # ablation variants (same seed => identical random conditions).
    seed = set_global_seed(config.seed)

    logger = get_logger(
        "RLDPDFull",
        os.path.join(config.output_dir, "run_full_rl_dpd.log")
    )

    logger.info("========== RL-DPD Full Pipeline Start ==========")

    # Budget / Ablation sanity check
    ablation_mode = getattr(config, "ablation_mode", "none")
    light_budget = getattr(config, "light_budget", False)

    logger.info("========== Budget & Ablation Check ==========")
    logger.info(f"task_name={config.task_name}, task_type={config.task_type}")
    logger.info(f"ablation_mode={ablation_mode}, light_budget={light_budget}")
    logger.info(
        f"eval_subset_size={getattr(config,'eval_subset_size',None)}, "
        f"mab_max_iters={getattr(config,'mab_max_iters',None)}, "
        f"mab_top_k={getattr(config,'mab_top_k',None)}, "
        f"ddqn_max_steps={getattr(config,'ddqn_max_steps',None)}"
    )
    logger.info(
        f"mab_kd_epochs={getattr(config,'mab_kd_epochs',None)}, "
        f"ddqn_kd_epochs={getattr(config,'ddqn_kd_epochs',None)}, "
        f"final_kd_epochs={getattr(config,'final_kd_epochs',None)}"
    )
    logger.info(
        f"alpha_perf={getattr(config,'alpha_perf',None)}, "
        f"beta_comp={getattr(config,'beta_comp',None)}, "
        f"reward_use_baseline_norm={getattr(config,'reward_use_baseline_norm',None)}, "
        f"seed={seed}"
    )
    logger.info("=============================================")

    try:
        for h in logger.handlers:
            h.flush()
    except Exception:
        pass

    logger.info(f"Task: {config.task_name}, type={config.task_type}")

    # Stage-1: MAB
    mab_result_path = os.path.join(config.output_dir, "mab_top_rates.json")

    if ablation_mode in ["fixed_0_5", "ddqn_only"]:
        logger.info(f"[Ablation] {ablation_mode}: skip MAB stage.")
    else:
        if not os.path.exists(mab_result_path):
            logger.info("MAB result not found, running MAB stage...")
            run_mab_stage.main()
        else:
            logger.info(f"Found existing MAB result: {mab_result_path}, skip MAB stage.")

    # Stage-2: DDQN
    ddqn_result_path = os.path.join(config.output_dir, "ddqn_best_rate.json")

    if ablation_mode in ["fixed_0_5", "mab_only"]:
        logger.info(f"[Ablation] {ablation_mode}: skip DDQN stage.")
    elif ablation_mode == "ddqn_only":
        if not os.path.exists(ddqn_result_path):
            logger.info("DDQN-only result not found, running DDQN-only search...")
            run_ddqn_stage.run_ddqn_only(config)
        else:
            logger.info(f"Found existing DDQN result: {ddqn_result_path}, skip DDQN-only search.")
    else:
        if not os.path.exists(ddqn_result_path):
            logger.info("DDQN result not found, running DDQN stage...")
            run_ddqn_stage.main()
        else:
            logger.info(f"Found existing DDQN result: {ddqn_result_path}, skip DDQN stage.")

    # Decide final pruning rate
    if ablation_mode == "fixed_0_5":
        best_pruning_rate = float(getattr(config, "fixed_pruning_rate", 0.5))
        logger.info(f"[Ablation] fixed_0_5: use pruning_rate={best_pruning_rate:.2f}")

    elif ablation_mode == "mab_only":
        if not os.path.exists(mab_result_path):
            raise FileNotFoundError(
                f"[Ablation mab_only] Expected MAB result at {mab_result_path} but not found."
            )
        mab_res = load_json(mab_result_path)
        top_rates = mab_res.get("top_rates", None)
        if not top_rates or len(top_rates) == 0:
            raise ValueError(f"[Ablation mab_only] Invalid mab_top_rates.json: {mab_res}")
        best_pruning_rate = float(top_rates[0])  # Top-1
        logger.info(f"[Ablation] mab_only: use MAB best rate={best_pruning_rate:.4f}")

    else:
        if not os.path.exists(ddqn_result_path):
            raise FileNotFoundError(
                f"Expected DDQN result at {ddqn_result_path} but not found."
            )
        ddqn_res = load_json(ddqn_result_path)
        best_pruning_rate = float(ddqn_res["best_pruning_rate"])
        logger.info(f"Global best pruning rate from DDQN: {best_pruning_rate:.4f}")

    # Load models & data for final distillation
    logger.info("Loading teacher, student_base and tokenizer for final distillation...")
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
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # Prune teacher with best rate
    logger.info(f"Pruning teacher model with pruning rate = {best_pruning_rate:.4f} ...")
    pruned_teacher = structured_prune_model(teacher, best_pruning_rate)

    # Final distillation
    logger.info("Starting final distillation on full train set...")
    t0 = time.time()

    student_final = copy.deepcopy(student_base)

    kd_res = run_distillation_for_pruning_rate(
        teacher=pruned_teacher,
        student=student_final,
        train_loader=train_loader,
        eval_loader=val_loader,
        config=config,
        stage="final",
    )

    total_time = time.time() - t0
    logger.info(
        "Final distillation done. "
        f"val_metric={kd_res['metric']:.4f}, "
        f"wall_time={total_time:.2f}s"
    )

    # Save final student
    save_dir = os.path.join(config.output_dir, "final_student_model")
    os.makedirs(save_dir, exist_ok=True)

    logger.info(f"Saving final student model to {save_dir} ...")
    student_final.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    summary_path = os.path.join(config.output_dir, "final_summary.json")
    save_json(
        {
            "ablation_mode": ablation_mode,
            "best_pruning_rate": float(best_pruning_rate),
            "final_val_metric": float(kd_res["metric"]),
            "final_last_loss": float(kd_res["last_loss"]),
            "total_wall_time": float(total_time),
        },
        summary_path,
    )

    logger.info(f"Saved final summary to {summary_path}")
    logger.info("========== RL-DPD Full Pipeline Finished ==========")


if __name__ == "__main__":
    main()
