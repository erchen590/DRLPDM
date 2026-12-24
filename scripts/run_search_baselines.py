# -*- coding: utf-8 -*-
"""Search-strategy baselines (reviewer comment 2): Grid / Random / Bayesian optimization.

All methods share:
- the same search interval [ddqn_min_pruning, ddqn_max_pruning] (default [0.15, 0.85])
- the same total evaluation budget (default: mab_max_iters + mab_top_k * ddqn_max_steps = 255)
- the same prune -> distill -> evaluate -> reward loop as the main search
- the same KD budget as the unified config (kd_max_steps=2000)

Examples:
  RLDPD_TASK_NAME=xsum RLDPD_OUTPUT_DIR=outputs/search_grid \
      python -m scripts.run_search_baselines --method grid

  RLDPD_TASK_NAME=xsum RLDPD_OUTPUT_DIR=outputs/search_random_s0 \
      python -m scripts.run_search_baselines --method random --seed 0

  RLDPD_TASK_NAME=xsum RLDPD_OUTPUT_DIR=outputs/search_bo_s0 \
      python -m scripts.run_search_baselines --method bo --seed 0

  # run all three in sequence (results in subdirs grid/, random/, bo/)
  RLDPD_TASK_NAME=xsum RLDPD_OUTPUT_DIR=outputs/search_all \
      python -m scripts.run_search_baselines --method all --seed 0
"""

import argparse
import copy
import os
import subprocess
import sys
import time

import numpy as np
import torch

from configs.config import RLDPDConfig
from models.transformer_loader import load_teacher_student
from models.pruning import structured_prune_model
from models.distillation import run_distillation_for_pruning_rate, evaluate_student
from rl.reward import compute_reward
from data.datasets import build_dataset, build_dataloaders
from utils.metrics import teacher_metric_cached
from utils.logging_utils import get_logger, save_json


def _empty_cache(device):
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def _evaluate_rate(config, teacher, student_base, loaders, teacher_metric,
                   baseline_metric, teacher_params, rate):
    pruned_teacher = structured_prune_model(teacher, float(rate))
    pruned_params = sum(p.numel() for p in pruned_teacher.parameters())
    compression_ratio = teacher_params / max(1, pruned_params)

    student = copy.deepcopy(student_base)
    kd_res = run_distillation_for_pruning_rate(
        teacher=pruned_teacher,
        student=student,
        train_loader=loaders["eval_subset"],
        eval_loader=loaders.get("score", loaders["val"]),
        config=config,
        stage="mab",
    )
    student_metric = float(kd_res["metric"])
    reward, _dbg = compute_reward(
        student_metric=student_metric,
        teacher_metric=teacher_metric,
        baseline_metric=baseline_metric,
        compression_ratio=compression_ratio,
        config=config,
    )
    del pruned_teacher, student
    _empty_cache(config.device)
    return float(reward), student_metric, float(compression_ratio)


def _final_distill(config, teacher, student_base, tokenizer, loaders, best_rate):
    pruned_teacher = structured_prune_model(teacher, float(best_rate))
    student_final = copy.deepcopy(student_base)
    kd_res = run_distillation_for_pruning_rate(
        teacher=pruned_teacher,
        student=student_final,
        train_loader=loaders["train"],
        eval_loader=loaders["val"],
        config=config,
        stage="final",
    )
    save_dir = os.path.join(config.output_dir, "final_student_model")
    os.makedirs(save_dir, exist_ok=True)
    student_final.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    return kd_res


def run_search(method, evaluate_rate, lo, hi, budget, seed, logger):
    trace = []
    best = {"reward": -1e9, "rate": None, "student_metric": None, "compression_ratio": None}

    def step_eval(rate):
        reward, sm, cr = evaluate_rate(rate)
        rec = {
            "step": len(trace) + 1,
            "rate": round(float(rate), 6),
            "reward": float(reward),
            "student_metric": float(sm),
            "compression_ratio": float(cr),
        }
        trace.append(rec)
        if reward > best["reward"]:
            best.update({
                "reward": float(reward),
                "rate": float(rate),
                "student_metric": float(sm),
                "compression_ratio": float(cr),
            })
        logger.info(
            f"[{method}] step {len(trace)}/{budget} rate={rate:.4f} "
            f"reward={reward:.4f} metric={sm:.4f}"
        )
        return rec

    if method == "grid":
        for r in np.linspace(lo, hi, int(budget)):
            step_eval(r)

    elif method == "random":
        rng = np.random.default_rng(seed)
        for r in rng.uniform(lo, hi, int(budget)):
            step_eval(r)

    elif method == "bo":
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
            from scipy.stats import norm
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(f"BO requires scikit-learn and scipy: {exc}")

        rng = np.random.default_rng(seed)
        n_init = min(10, int(budget))
        for _ in range(n_init):
            step_eval(float(rng.uniform(lo, hi)))

        grid = np.linspace(lo, hi, 2000)

        def fit_gp():
            X = np.array([[t["rate"]] for t in trace], dtype=float)
            y = np.array([t["reward"] for t in trace], dtype=float)
            kernel = (
                ConstantKernel(1.0, (1e-3, 1e3))
                * Matern(length_scale=0.2, length_scale_bounds=(1e-2, 2.0), nu=2.5)
                + WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-5, 1.0))
            )
            gpr = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                random_state=seed,
                n_restarts_optimizer=1,
            )
            gpr.fit(X, y)
            return gpr

        while len(trace) < int(budget):
            gpr = fit_gp()
            y_best = max(t["reward"] for t in trace)
            mu, sigma = gpr.predict(grid.reshape(-1, 1), return_std=True)
            sigma = np.maximum(sigma, 1e-9)
            z = (mu - y_best) / sigma
            ei = (mu - y_best) * norm.cdf(z) + sigma * norm.pdf(z)

            x_ev = np.array([t["rate"] for t in trace], dtype=float)
            for i, g in enumerate(grid):
                if np.min(np.abs(x_ev - g)) < 1e-4:
                    ei[i] = -1e100

            pick = float(grid[int(np.argmax(ei))])
            step_eval(pick)
    else:
        raise ValueError(f"Unknown method: {method}")

    return trace, best


def _run_one(method, config, teacher, student_base, tokenizer, loaders,
             teacher_metric, baseline_metric, teacher_params, lo, hi, budget,
             seed, out_dir, skip_final):
    config.output_dir = out_dir
    os.makedirs(out_dir, exist_ok=True)
    logger = get_logger(f"Search_{method}", os.path.join(out_dir, f"search_{method}.log"))

    logger.info(
        f"==== {method} search: interval=[{lo}, {hi}], budget={budget}, seed={seed}, "
        f"kd_max_steps={getattr(config, 'kd_max_steps', 2000)} ===="
    )

    t0 = time.time()

    def evaluate_rate(rate):
        return _evaluate_rate(
            config=config,
            teacher=teacher,
            student_base=student_base,
            loaders=loaders,
            teacher_metric=teacher_metric,
            baseline_metric=baseline_metric,
            teacher_params=teacher_params,
            rate=rate,
        )

    trace, best = run_search(method, evaluate_rate, lo, hi, budget, seed, logger)
    elapsed = time.time() - t0

    save_json(
        {
            "method": method,
            "budget": int(budget),
            "seed": int(seed),
            "search_range": [float(lo), float(hi)],
            "teacher_metric": float(teacher_metric),
            "eval_subset_size": int(config.eval_subset_size),
            "search_time_sec": float(elapsed),
            "best": best,
            "trace": trace,
        },
        os.path.join(out_dir, "search_trace.json"),
    )

    logger.info(
        f"==== {method} done in {elapsed:.1f}s: best_rate={best['rate']} "
        f"best_reward={best['reward']:.4f} metric={best['student_metric']:.4f} ===="
    )

    if not skip_final and best["rate"] is not None:
        kd_res = _final_distill(config, teacher, student_base, tokenizer, loaders, best["rate"])
        save_json(
            {
                "ablation_mode": f"search_{method}",
                "best_pruning_rate": float(best["rate"]),
                "final_val_metric": float(kd_res["metric"]),
                "final_last_loss": float(kd_res["last_loss"]),
                "search_method": method,
                "search_budget": int(budget),
                "search_seed": int(seed),
            },
            os.path.join(out_dir, "final_summary.json"),
        )

        env = os.environ.copy()
        env["RLDPD_OUTPUT_DIR"] = out_dir
        subprocess.run([sys.executable, "-m", "scripts.compare_results"], env=env, check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["grid", "random", "bo", "all"], default="grid")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output_dir", type=str, default=None)
    ap.add_argument("--skip_final", action="store_true")
    args = ap.parse_args()

    config = RLDPDConfig()
    from utils.seeding import set_global_seed

    set_global_seed(config.seed)
    if args.output_dir:
        config.output_dir = args.output_dir
    os.makedirs(config.output_dir, exist_ok=True)

    budget = (
        int(args.budget)
        if args.budget is not None
        else int(config.mab_max_iters + config.mab_top_k * config.ddqn_max_steps)
    )
    lo, hi = float(config.ddqn_min_pruning), float(config.ddqn_max_pruning)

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

    teacher_eval = teacher_metric_cached(
        config,
        lambda: evaluate_student(teacher, loaders["val"], config, tokenizer=tokenizer),
    )
    teacher_metric = float(teacher_eval["metric"])
    teacher_params = sum(p.numel() for p in teacher.parameters())

    from rl.baseline import compute_baseline_metric
    base_logger = get_logger("SearchBaselines", os.path.join(config.output_dir, "search_baselines.log"))
    base_logger.info(f"teacher_metric={teacher_metric:.6f} teacher_params={teacher_params} eval_subset={config.eval_subset_size} kd_max_steps={config.kd_max_steps}")
    baseline_metric = compute_baseline_metric(
        config=config,
        teacher=teacher,
        student_base=student_base,
        train_loader=loaders["eval_subset"],
        eval_loader=loaders["val"],
        teacher_metric=teacher_metric,
        stage="mab",
        logger=base_logger,
    )

    base_out = config.output_dir
    methods = ["grid", "random", "bo"] if args.method == "all" else [args.method]

    for method in methods:
        out_dir = os.path.join(base_out, method) if args.method == "all" else base_out
        _run_one(
            method=method,
            config=config,
            teacher=teacher,
            student_base=student_base,
            tokenizer=tokenizer,
            loaders=loaders,
            teacher_metric=teacher_metric,
            baseline_metric=baseline_metric,
            teacher_params=teacher_params,
            lo=lo,
            hi=hi,
            budget=budget,
            seed=args.seed,
            out_dir=out_dir,
            skip_final=args.skip_final,
        )


if __name__ == "__main__":
    main()
