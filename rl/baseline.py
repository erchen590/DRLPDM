import copy
import torch
from configs.config import RLDPDConfig
from models.distillation import run_distillation_for_pruning_rate, evaluate_student


def maybe_empty_cache(device: str):
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def compute_baseline_metric(
    config,
    teacher,
    student_base,
    train_loader,
    eval_loader,
    teacher_metric,
    stage,
    logger=None,
):
    """
    Return baseline_metric for reward normalization:
      perf_term = (student_metric - baseline) / (teacher_metric - baseline)
    """

    mode = getattr(config, "baseline_mode", "task_default")

    # 1) task_default baseline
    if mode == "task_default":
        if config.task_type == "text_classification":
            baseline = 1.0 / max(1, config.num_labels)

        elif config.task_type == "qa":
            ratio = getattr(config, "qa_baseline_ratio", 0.2)
            baseline = float(ratio) * float(teacher_metric)

        elif config.task_type == "text_generation":
            # e.g., XSUM ROUGE-L baseline (proxy)
            baseline = float(getattr(config, "textgen_baseline", 0.1))

        elif config.task_type == "code_generation":
            # Use a small constant baseline as a stabilizer.
            baseline = float(getattr(config, "codegen_baseline", 1.5))
            baseline = min(baseline, float(teacher_metric) - 1e-6)
            baseline = max(0.0, baseline)

        else:
            baseline = 0.0

        if logger:
            logger.info(f"[Baseline] task_default baseline={baseline:.6f} (task_type={config.task_type})")
        return baseline

    # 2) teacher as baseline
    if mode == "teacher":
        if logger:
            logger.info(f"[Baseline] teacher baseline={float(teacher_metric):.6f}")
        return float(teacher_metric)

    # 3) kd_unpruned (optional, stronger baseline)
    if mode == "kd_unpruned":
        # Train an unpruned student for a few epochs and evaluate as baseline
        if logger:
            logger.info("[Baseline] Running kd_unpruned baseline distillation ...")

        student = copy.deepcopy(student_base)
        maybe_empty_cache(config.device)

        # Run KD at pruning_rate=0.0 (unpruned)
        _ = run_distillation_for_pruning_rate(
            teacher=teacher,
            student=student,
            train_loader=train_loader,
            eval_loader=eval_loader,
            config=config,
            pruning_rate=0.0,
            stage=stage,
            logger=logger,
        )
        baseline = evaluate_student(student, eval_loader, config, logger=logger)
        if logger:
            logger.info(f"[Baseline] kd_unpruned baseline={float(baseline):.6f}")
        return float(baseline)

    raise ValueError(f"Unknown baseline_mode={mode}")
