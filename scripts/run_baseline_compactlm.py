import os, json, time, copy
import torch

from configs.config import RLDPDConfig
from models.transformer_loader import load_teacher_student
from data.datasets import build_dataset, build_dataloaders
from models.pruning import structured_prune_model
from models.distillation import run_distillation_for_pruning_rate, evaluate_student


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    config = RLDPDConfig()

    config.student_model_name = config.teacher_model_name
    print(f"[CompactLM] Forcing student = teacher = {config.teacher_model_name}", flush=True)

    os.makedirs(config.output_dir, exist_ok=True)
    out_dir = os.path.join(config.output_dir, "baselines")
    os.makedirs(out_dir, exist_ok=True)

    pruning_rates = [0.5]

    teacher, student_base, tokenizer = load_teacher_student(config)
    train_ds, val_ds = build_dataset(config, tokenizer)

    loaders = build_dataloaders(
        train_ds=train_ds,
        val_ds=val_ds,
        batch_size=config.batch_size,
        eval_subset_size=config.eval_subset_size,
        seed=config.base_seed,
    )

    train_loader = loaders["train"]
    val_loader = loaders["eval_subset"]

    device = config.device

    teacher = teacher.to(device).eval()
    base_student = student_base

    print("\n[CompactLM] Evaluating teacher (upper bound)...", flush=True)
    teacher_metric = evaluate_student(teacher, val_loader, config, tokenizer=tokenizer)["metric"]
    print(f"[CompactLM] Teacher ROUGE-L = {teacher_metric:.4f}", flush=True)

    base_student_params = count_params(base_student)

    results = []
    for r in pruning_rates:
        print(f"\n{'='*60}")
        print(f"[CompactLM] pruning_rate={r:.2f}")
        print(f"{'='*60}")

        pruned_student = structured_prune_model(base_student, r)
        pruned_student = pruned_student.to(device)

        pruned_student_params = count_params(pruned_student)
        compression_ratio = base_student_params / max(1, pruned_student_params)

        print(f"[CompactLM] base_params={base_student_params:,} pruned_params={pruned_student_params:,} compression={compression_ratio:.2f}x", flush=True)

        # KD：用未剪 teacher 蒸馏剪枝后的 student
        t0 = time.time()
        kd_res = run_distillation_for_pruning_rate(
            teacher=teacher,
            student=pruned_student,
            train_loader=train_loader,
            eval_loader=val_loader,
            config=config,
            stage="final",
        )
        wall = time.time() - t0

        results.append({
            "method": "CompactLM",
            "pruned_model": "student",
            "pruning_rate": float(r),
            "rougeL": float(kd_res["metric"]),
            "compression_ratio": float(compression_ratio),
            "teacher_metric": float(teacher_metric),
            "base_model_params": int(base_student_params),
            "pruned_model_params": int(pruned_student_params),
            "wall_time_s": float(wall),
        })

        print(f"\n[CompactLM] RESULT: ROUGE-L={kd_res['metric']:.4f} | compression={compression_ratio:.2f}x", flush=True)

        # 释放显存
        del pruned_student
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    # 保存结果
    save_path = os.path.join(out_dir, "compactlm_xsum.json")

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"[OK] Saved to {save_path}")
    print(f"{'='*60}")

    # 打印汇总表格
    print("\n[SUMMARY]")
    print(f"{'Method':<15} {'Pruning':<10} {'ROUGE-L':<10} {'Compress':<10} {'Teacher':<10}")
    print("-" * 55)
    for res in results:
        print(f"{res['method']:<15} {res['pruning_rate']:<10.2f} {res['rougeL']:<10.4f} {res['compression_ratio']:<10.2f}x {res['teacher_metric']:<10.4f}")


if __name__ == "__main__":
    main()
