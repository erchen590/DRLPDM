"""
在完整验证集上评估：
1) 未剪枝的 teacher
2) 未蒸馏的 student_base

用途：
- 看 teacher 本身到底有多强
- 看 student 在完全没蒸馏前的基线性能
"""

import os
from configs.config import RLDPDConfig
from models.transformer_loader import load_teacher_student
from data.datasets import (
    build_text_cls_from_csv,
    build_dataloaders,
)
from models.distillation import evaluate_student
from utils.logging_utils import get_logger


def main():


    config = RLDPDConfig()

    logger = get_logger("EvalBaselines",
                        os.path.join(config.output_dir, "eval_baselines.log"))

    logger.info("===> Loading teacher & student_base ...")
    teacher, student_base, tokenizer = load_teacher_student(config)

    logger.info("===> Loading full train/val datasets ...")
    train_ds, val_ds = build_text_cls_from_csv(
        tokenizer=tokenizer,
        train_file=config.train_file,
        val_file=config.val_file,
        text_column=config.text_column,
        label_column=config.label_column,
        max_length=config.max_length,
    )

    loaders = build_dataloaders(
        train_ds=train_ds,
        val_ds=val_ds,
        batch_size=config.batch_size,
        eval_subset_size=config.eval_subset_size,
    )
    full_val_loader = loaders["val"]

    logger.info("===> Evaluating TEACHER on full validation set ...")
    teacher_res = evaluate_student(
        teacher,
        full_val_loader,
        config,
    )
    teacher_metric = teacher_res["metric"]
    logger.info(f"[BASELINE] Teacher metric on full val = {teacher_metric:.4f}")

    logger.info("===> Evaluating STUDENT_BASE on full validation set ...")
    student_res = evaluate_student(
        student_base,
        full_val_loader,
        config,
    )
    student_metric = student_res["metric"]
    logger.info(f"[BASELINE] Student_base metric on full val = {student_metric:.4f}")

    print("===========================================")
    print(f"Teacher on full val      = {teacher_metric:.4f}")
    print(f"Student_base on full val = {student_metric:.4f}")
    print("===========================================")


if __name__ == "__main__":
    main()
