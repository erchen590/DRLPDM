# -*- coding: utf-8 -*-
"""Baselines for reviewer comment 5.

Modes:
- standard_kd      : unpruned teacher -> student KD (same student/data/budget as the DRLPDM final distillation)
- student_finetune : supervised fine-tuning of the student with hard labels only (kd_alpha = 0)

Both use stage="final" so the budget is kd_max_steps = 2000 on the full training set.

Examples:
  RLDPD_TASK_NAME=xsum RLDPD_OUTPUT_DIR=outputs/standard_kd \
      python -m scripts.run_kd_baselines --mode standard_kd

  RLDPD_TASK_NAME=xsum RLDPD_OUTPUT_DIR=outputs/student_finetune \
      python -m scripts.run_kd_baselines --mode student_finetune

  # both
  RLDPD_TASK_NAME=xsum RLDPD_OUTPUT_DIR=outputs/kd_baselines \
      python -m scripts.run_kd_baselines --mode all
"""

import argparse
import copy
import os
import subprocess
import sys

from configs.config import RLDPDConfig
from models.transformer_loader import load_teacher_student
from data.datasets import build_dataset, build_dataloaders
from models.distillation import run_distillation_for_pruning_rate
from utils.logging_utils import get_logger, save_json


def _run_mode(mode, config, teacher, student_base, tokenizer, loaders, out_dir):
    config.output_dir = out_dir
    config.ablation_mode = "none"  # baselines use the normal (non-ablation) reward/config

    if mode == "student_finetune":
        # CE-only supervised fine-tuning: disable the KD term in the loss.
        config.kd_alpha = 0.0
        config.final_kd_alpha = 0.0

    logger = get_logger(f"Baseline_{mode}", os.path.join(out_dir, f"{mode}.log"))
    logger.info(
        f"==== {mode}: teacher_pruned=False, stage=final, kd_max_steps="
        f"{getattr(config, 'kd_max_steps', 2000)}, kd_alpha="
        f"{getattr(config, 'kd_alpha', 0.5)} ===="
    )

    student = copy.deepcopy(student_base)
    t_teacher = teacher if mode == "standard_kd" else teacher  # teacher kept for API compatibility

    kd_res = run_distillation_for_pruning_rate(
        teacher=t_teacher,
        student=student,
        train_loader=loaders["train"],
        eval_loader=loaders["val"],
        config=config,
        stage="final",
    )

    save_dir = os.path.join(out_dir, "final_student_model")
    os.makedirs(save_dir, exist_ok=True)
    student.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    save_json(
        {
            "ablation_mode": mode,
            "baseline_mode": mode,
            "teacher_pruned": False,
            "best_pruning_rate": 0.0,
            "final_val_metric": float(kd_res["metric"]),
            "final_last_loss": float(kd_res["last_loss"]),
        },
        os.path.join(out_dir, "final_summary.json"),
    )
    logger.info(f"{mode} done: metric={kd_res['metric']:.4f}, loss={kd_res['last_loss']:.4f}")

    env = os.environ.copy()
    env["RLDPD_OUTPUT_DIR"] = out_dir
    subprocess.run([sys.executable, "-m", "scripts.compare_results"], env=env, check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["standard_kd", "student_finetune", "all"], default="standard_kd")
    ap.add_argument("--output_dir", type=str, default=None)
    args = ap.parse_args()

    config = RLDPDConfig()
    from utils.seeding import set_global_seed

    set_global_seed(config.seed)
    if args.output_dir:
        config.output_dir = args.output_dir
    os.makedirs(config.output_dir, exist_ok=True)

    teacher, student_base, tokenizer = load_teacher_student(config)
    teacher.to(config.device)
    teacher.eval()

    train_ds, val_ds = build_dataset(config, tokenizer)
    loaders = build_dataloaders(
        train_ds=train_ds,
        val_ds=val_ds,
        batch_size=config.batch_size,
        eval_subset_size=config.eval_subset_size,
        score_subset_size=getattr(config, "score_subset_size", 0),
    )

    base_out = config.output_dir
    modes = ["standard_kd", "student_finetune"] if args.mode == "all" else [args.mode]

    for mode in modes:
        out_dir = os.path.join(base_out, mode) if args.mode == "all" else base_out
        os.makedirs(out_dir, exist_ok=True)
        cfg = copy.deepcopy(config)
        _run_mode(mode, cfg, teacher, student_base, tokenizer, loaders, out_dir)


if __name__ == "__main__":
    main()
