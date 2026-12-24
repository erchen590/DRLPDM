import os
import time
import json
from prettytable import PrettyTable

from configs.config import RLDPDConfig
from models.transformer_loader import load_teacher_student
from data.datasets import build_dataset, build_dataloaders
from models.distillation import evaluate_student

from transformers import (
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def _load_student_by_task(config, student_dir):
    if config.task_type == "qa":
        return AutoModelForQuestionAnswering.from_pretrained(student_dir)
    if config.task_type == "text_classification":
        return AutoModelForSequenceClassification.from_pretrained(student_dir)
    if config.task_type == "text_generation":
        return AutoModelForSeq2SeqLM.from_pretrained(student_dir)
    if config.task_type == "code_generation":
        return AutoModelForCausalLM.from_pretrained(student_dir)
    raise ValueError(f"Unsupported task_type={config.task_type!r} for compare_results")


def main():
    config = RLDPDConfig()
    device = config.device

    ablation_mode = getattr(config, "ablation_mode", "none")

    print(f"正在对比任务: {config.task_name}")
    print(f"结果目录: {config.output_dir}")
    print(f"task_type: {config.task_type}")
    print(f"ablation_mode: {ablation_mode}")

    os.makedirs(config.output_dir, exist_ok=True)

    _, _, tokenizer = load_teacher_student(config)
    _, val_ds = build_dataset(config, tokenizer)

    eval_subset_size = getattr(config, "eval_subset_size", 200)

    loaders = build_dataloaders(
        train_ds=val_ds,
        val_ds=val_ds,
        batch_size=config.batch_size,
        eval_subset_size=eval_subset_size,
    )
    val_loader = loaders["val"]

    # Teacher
    print("⏳ Loading Teacher (fine-tuned if exists)...")
    teacher, _, _ = load_teacher_student(config)
    teacher.to(device)
    teacher.eval()
    teacher_params = count_parameters(teacher)

    from utils.metrics import teacher_metric_cached

    t0 = time.time()
    teacher_res = teacher_metric_cached(
        config,
        lambda: evaluate_student(
            teacher,
            val_loader,
            config,
            tokenizer=tokenizer if config.task_type == "text_generation" else None,
        ),
    )
    teacher_time = time.time() - t0
    teacher_metric = float(teacher_res["metric"])

    # Student
    student_path = os.path.join(config.output_dir, "final_student_model")
    print(f"⏳ Loading Student from {student_path}...")
    if not os.path.exists(student_path):
        print(f"Missing {student_path}; run scripts/run_full_rl_dpd.py first.")
        return

    student = _load_student_by_task(config, student_path)
    student.to(device)
    student.eval()
    student_params = count_parameters(student)

    reused_metric = None
    if os.getenv("RLDPD_REUSE_FINAL_METRIC", "0") == "1":
        summary_path = os.path.join(config.output_dir, "final_summary.json")
        if os.path.exists(summary_path):
            try:
                with open(summary_path, encoding="utf-8") as fh:
                    reused_metric = float(json.load(fh)["final_val_metric"])
            except Exception:
                reused_metric = None

    t0 = time.time()
    if reused_metric is not None:
        student_time = 0.0
        student_metric = reused_metric
        print("Reusing final_val_metric from final_summary.json (student evaluation skipped).")
    else:
        student_res = evaluate_student(
            student,
            val_loader,
            config,
            tokenizer=tokenizer if config.task_type == "text_generation" else None,
        )
        student_time = time.time() - t0
        student_metric = float(student_res["metric"])

    # Report (console)
    compression_ratio = teacher_params / max(1, student_params)
    metric_drop = teacher_metric - student_metric

    table = PrettyTable()
    table.field_names = ["Model", "Params (M)", "Metric", "Time (s)", "Compression"]

    table.add_row(
        ["Teacher", f"{teacher_params/1e6:.2f}", f"{teacher_metric:.4f}", f"{teacher_time:.2f}", "1.00x"]
    )
    table.add_row(
        [
            "Student",
            f"{student_params/1e6:.2f}",
            f"{student_metric:.4f}",
            f"{student_time:.2f}",
            f"{compression_ratio:.2f}x",
        ]
    )

    print("\n" + "=" * 60)
    print(f"Comparison Report [{config.task_name.upper()} | {config.task_type}]")
    print("=" * 60)
    print(table)
    print("-" * 60)
    print(f"Metric Drop:    {metric_drop:.4f}")
    print(f"Params Removed: {(1 - 1/compression_ratio) * 100:.2f}%")
    print("=" * 60 + "\n")

    # Save results
    save_json_path = os.path.join(config.output_dir, "final_comparison.json")
    save_txt_path = os.path.join(config.output_dir, "final_comparison.txt")

    result_dict = {
        "task_name": config.task_name,
        "task_type": config.task_type,
        "ablation_mode": ablation_mode,
        "eval_subset_size": eval_subset_size,
        "teacher": {
            "params": int(teacher_params),
            "metric": float(teacher_metric),
            "eval_time": float(teacher_time),
        },
        "student": {
            "params": int(student_params),
            "metric": float(student_metric),
            "eval_time": float(student_time),
        },
        "compression_ratio": float(compression_ratio),
        "metric_drop": float(metric_drop),
        "params_removed_percent": float((1 - 1 / compression_ratio) * 100),
    }

    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)

    with open(save_txt_path, "w", encoding="utf-8") as f:
        f.write(f"Comparison Report [{config.task_name.upper()} | {config.task_type}]\n")
        f.write(f"Ablation mode: {ablation_mode}\n")
        f.write(f"Eval subset size: {eval_subset_size}\n")
        f.write("=" * 60 + "\n")
        f.write(str(table) + "\n")
        f.write("-" * 60 + "\n")
        f.write(f"Metric Drop: {metric_drop:.4f}\n")
        f.write(f"Params Removed: {(1 - 1/compression_ratio) * 100:.2f}%\n")
        f.write("=" * 60 + "\n")

    print(f"Comparison results saved to:")
    print(f"   - {save_json_path}")
    print(f"   - {save_txt_path}")


if __name__ == "__main__":
    main()
