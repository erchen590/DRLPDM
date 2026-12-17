import os, json, time, copy, argparse, random
import numpy as np
import torch

from configs.config import RLDPDConfig
from models.transformer_loader import load_teacher_student
from data.datasets import build_dataset, build_dataloaders
from models.distillation import run_distillation_for_pruning_rate, evaluate_student
from models.pruning import structured_prune_model


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    set_seed(42)

    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=["wanda", "alphapruning", "llmpruner", "sparse_upper"])
    ap.add_argument("--pruning_rate", type=float, default=0.5)
    ap.add_argument("--sparsity", type=float, default=0.5)
    ap.add_argument("--save_name", type=str, default=None)
    args = ap.parse_args()

    config = RLDPDConfig()
    os.makedirs(config.output_dir, exist_ok=True)
    out_dir = os.path.join(config.output_dir, "baselines")
    os.makedirs(out_dir, exist_ok=True)

    teacher, student_base, tokenizer = load_teacher_student(config)
    train_ds, val_ds = build_dataset(config, tokenizer)
    loaders = build_dataloaders(
        train_ds, val_ds,
        batch_size=config.batch_size,
        eval_subset_size=config.eval_subset_size,
        seed=42,  # 固定采样
    )

    train_loader = loaders["train"]
    val_loader = loaders["eval_subset"]
    calib_loader = loaders["eval_subset"]

    device = config.device
    teacher = teacher.to(device).eval()

    teacher_cache_path = os.path.join(out_dir, "teacher_metric.json")
    if os.path.exists(teacher_cache_path):
        with open(teacher_cache_path, "r") as f:
            teacher_metric = json.load(f)["metric"]
        print(f"[Cached] Teacher metric = {teacher_metric:.4f}")
    else:
        teacher_metric = evaluate_student(teacher, val_loader, config, tokenizer=tokenizer)["metric"]
        print(f"[Eval] Teacher metric = {teacher_metric:.4f}")
        with open(teacher_cache_path, "w") as f:
            json.dump({"metric": teacher_metric}, f)

    method = args.method
    r = float(args.pruning_rate)

    print(f"\n{'='*60}")
    print(f"[{method}] pruning_rate={r}")
    print(f"{'='*60}")

    if method == "wanda":
        from models.wanda_importance import collect_wanda_stats_bart
        from models.wanda_prune import structured_prune_bart_wanda

        stats = collect_wanda_stats_bart(teacher, calib_loader, device=device, num_batches=16)
        pruned_student = structured_prune_bart_wanda(copy.deepcopy(student_base), r, stats).to(device)

        base_params = count_params(student_base)
        pruned_params = count_params(pruned_student)
        compression_ratio = base_params / max(1, pruned_params)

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

        res = {
            "method": "Wanda",
            "pruned_model": "student",
            "pruning_rate": r,
            "rougeL": float(kd_res["metric"]),
            "compression_ratio": float(compression_ratio),
            "teacher_metric": float(teacher_metric),
            "wall_time_s": float(wall),
        }

    elif method == "alphapruning":
        from models.alphapruning import allocate_layer_pruning_rates_bart, structured_prune_bart_layerwise

        layer_rates = allocate_layer_pruning_rates_bart(student_base, r)
        pruned_student = structured_prune_bart_layerwise(copy.deepcopy(student_base), layer_rates).to(device)

        base_params = count_params(student_base)
        pruned_params = count_params(pruned_student)
        compression_ratio = base_params / max(1, pruned_params)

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

        res = {
            "method": "AlphaPruning",
            "pruned_model": "student",
            "pruning_rate": r,
            "rougeL": float(kd_res["metric"]),
            "compression_ratio": float(compression_ratio),
            "teacher_metric": float(teacher_metric),
            "wall_time_s": float(wall),
        }

    elif method == "llmpruner":
        from models.llmpruner_like import llmpruner_like_progressive_kd

        base_params = count_params(student_base)
        pruned_student = structured_prune_model(copy.deepcopy(student_base), r).to(device)
        pruned_params = count_params(pruned_student)
        compression_ratio = base_params / max(1, pruned_params)

        t0 = time.time()
        kd_res = llmpruner_like_progressive_kd(
            teacher=teacher,
            student=pruned_student,
            train_loader=train_loader,
            eval_loader=val_loader,
            config=config,
            final_pruning_rate=r,
            steps=4,
        )
        wall = time.time() - t0

        res = {
            "method": "LLM-Pruner-like",
            "pruned_model": "student",
            "pruning_rate": r,
            "rougeL": float(kd_res["metric"]),
            "compression_ratio": float(compression_ratio),
            "teacher_metric": float(teacher_metric),
            "wall_time_s": float(wall),
        }

    elif method == "sparse_upper":
        from models.sparse_prune import sparse_prune_student_magnitude

        sparsity = float(args.sparsity)
        sparse_student, nnz_ratio = sparse_prune_student_magnitude(copy.deepcopy(student_base), sparsity)
        sparse_student = sparse_student.to(device)

        t0 = time.time()
        kd_res = run_distillation_for_pruning_rate(
            teacher=teacher,
            student=sparse_student,
            train_loader=train_loader,
            eval_loader=val_loader,
            config=config,
            stage="final",
        )
        wall = time.time() - t0

        res = {
            "method": "Sparse-upper",
            "sparsity": sparsity,
            "rougeL": float(kd_res["metric"]),
            "compression_ratio": float(1.0 / max(1e-8, nnz_ratio)),
            "teacher_metric": float(teacher_metric),
            "wall_time_s": float(wall),
        }

    else:
        raise ValueError(method)

    save_name = args.save_name or f"{method}_r{r:.2f}.json"
    save_path = os.path.join(out_dir, save_name)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Saved -> {save_path}")
    print(f"[RESULT] {method}: ROUGE-L={res['rougeL']:.4f}, compression={res['compression_ratio']:.2f}x")


if __name__ == "__main__":
    main()
