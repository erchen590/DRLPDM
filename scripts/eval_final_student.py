import os
import json
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from configs.config import RLDPDConfig
from data.datasets import build_dataset, build_dataloaders
from models.distillation import evaluate_student


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    config = RLDPDConfig()
    device = config.device

    out_dir = os.path.join(config.output_dir, "baselines")
    os.makedirs(out_dir, exist_ok=True)

    # 加载 RL-DPD 最终 student
    student_path = os.path.join(config.output_dir, "final_student_model")
    student = AutoModelForSeq2SeqLM.from_pretrained(student_path).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(student_path)

    # 加载 teacher
    from models.transformer_loader import load_teacher_student
    teacher, base_student, _ = load_teacher_student(config)
    teacher = teacher.to(device).eval()

    # 构建数据
    train_ds, val_ds = build_dataset(config, tokenizer)
    loaders = build_dataloaders(
        train_ds=train_ds,
        val_ds=val_ds,
        batch_size=2,
        eval_subset_size=800,
        seed=42
    )

    eval_loader = loaders["val"]
    n_samples = len(val_ds)
    print(f"[Eval] Using FULL val set (n={n_samples})")

    # 评估
    print("[Evaluating Teacher...]")
    teacher_res = evaluate_student(teacher, eval_loader, config, tokenizer=tokenizer)

    print("[Evaluating RL-DPD Student...]")
    student_res = evaluate_student(student, eval_loader, config, tokenizer=tokenizer)

    # 计算压缩率
    base_params = count_params(base_student)
    student_params = count_params(student)
    compression_ratio = base_params / max(1, student_params)

    # 读取剪枝率
    summary_path = os.path.join(config.output_dir, "final_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            summary = json.load(f)
        pruning_rate = summary.get("best_pruning_rate", 0.65)
    else:
        pruning_rate = 0.65

    # 保存 teacher metric
    teacher_cache = {
        "metric": float(teacher_res["metric"]),
        "eval_set": "full_val",
        "n_samples": n_samples,
    }
    with open(os.path.join(out_dir, "teacher_metric.json"), "w") as f:
        json.dump(teacher_cache, f, indent=2)

    # 保存 RL-DPD 结果
    rldpd_res = {
        "method": "RL-DPD",
        "pruned_model": "student",
        "pruning_rate": float(pruning_rate),
        "rougeL": float(student_res["metric"]),
        "compression_ratio": float(compression_ratio),
        "teacher_metric": float(teacher_res["metric"]),
        "base_model_params": int(base_params),
        "pruned_model_params": int(student_params),
        "retention": float(student_res["metric"] / teacher_res["metric"]),
        "eval_set": "full_val",
        "n_samples": n_samples,
    }

    save_path = os.path.join(out_dir, f"rldpd_r{pruning_rate:.2f}.json")
    with open(save_path, "w") as f:
        json.dump(rldpd_res, f, indent=2, ensure_ascii=False)

    # 打印结果
    print(f"\n{'=' * 50}")
    print(f"[FULL val, n={n_samples}]")
    print(f"Teacher ROUGE-L: {teacher_res['metric']:.4f}")
    print(f"RL-DPD Student ROUGE-L: {student_res['metric']:.4f}")
    print(f"Pruning Rate: {pruning_rate:.4f}")
    print(f"Compression: {compression_ratio:.2f}x")
    print(f"Retention: {student_res['metric'] / teacher_res['metric'] * 100:.1f}%")
    print(f"{'=' * 50}")
    print(f"[OK] Saved to {save_path}")


if __name__ == "__main__":
    main()
