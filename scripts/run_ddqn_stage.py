"""
阶段二：DDQN 精细搜索剪枝率
"""

import os
import copy
import torch
from configs.config import RLDPDConfig
from models.transformer_loader import load_teacher_student
from models.pruning import structured_prune_model
from models.distillation import run_distillation_for_pruning_rate
from rl.ddqn_agent import DDQNAgent
from rl.state import build_state
from rl.reward import compute_reward
from data.datasets import build_dataset, build_dataloaders
from utils.metrics import teacher_metric_cached
from utils.logging_utils import get_logger, load_json, save_json
from models.distillation import evaluate_student


def _maybe_empty_cache(device: str):
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def ddqn_search_for_interval(
    config: RLDPDConfig,
    teacher,
    student_base,
    loaders,
    r_center: float,
    teacher_metric: float,
    baseline_metric: float,
    teacher_params: int,
    delta: float = None,
):
    """
    针对一个局部区间 [r_center-Δ, r_center+Δ] 跑 DDQN。
    返回： best_rate, best_reward
    """
    logger = get_logger("DDQNStage")

    agent = DDQNAgent(
        config=config,
        center_rate=r_center,
        state_dim=5,
        action_dim=2,
        delta=config.ddqn_local_radius if delta is None else delta,
    )

    logger.info(
        f"Start DDQN search around r0={r_center:.3f}, "
        f"interval=[{agent.local_min:.3f}, {agent.local_max:.3f}]"
    )

    device = config.device
    pruning_rate = r_center
    prev_pruning_rate = r_center

    compression_ratio = 1.0
    student_metric = baseline_metric

    state = build_state(
        pruning_rate=pruning_rate,
        pruning_rate_prev=prev_pruning_rate,
        student_metric=student_metric,
        compression_ratio=compression_ratio,
        step=0,
        max_steps=config.ddqn_max_steps,
        config=config,
    )

    best_reward = -1e9
    best_rate = pruning_rate

    train_loader = loaders["eval_subset"]
    eval_loader = loaders.get("score", loaders["val"])

    for step in range(config.ddqn_max_steps):
        action = agent.select_action(state)

        new_pruning_rate = agent.adaptive_step(
            action=action,
            pruning_rate=pruning_rate,
            step_idx=step,
            max_steps=config.ddqn_max_steps,
        )

        pruned_teacher = structured_prune_model(teacher, new_pruning_rate)
        pruned_params = sum(p.numel() for p in pruned_teacher.parameters())
        compression_ratio = teacher_params / pruned_params

        student = copy.deepcopy(student_base)

        kd_res = run_distillation_for_pruning_rate(
            teacher=pruned_teacher,
            student=student,
            train_loader=train_loader,
            eval_loader=eval_loader,
            config=config,
            stage="ddqn",
        )
        student_metric = kd_res["metric"]

        reward, dbg = compute_reward(
            student_metric=student_metric,
            teacher_metric=teacher_metric,
            baseline_metric=baseline_metric,
            compression_ratio=compression_ratio,
            config=config,
        )

        next_state = build_state(
            pruning_rate=new_pruning_rate,
            pruning_rate_prev=pruning_rate,
            student_metric=student_metric,
            compression_ratio=compression_ratio,
            step=step + 1,
            max_steps=config.ddqn_max_steps,
            config=config,
        )

        done = step == config.ddqn_max_steps - 1

        agent.push_transition(state, action, reward, next_state, done)
        agent.update()
        if (step + 1) % config.ddqn_target_update_freq == 0:
            agent.soft_update_target(tau=1.0)

        if reward > best_reward:
            best_reward = reward
            best_rate = new_pruning_rate

        logger.info(
            f"[DDQN step {step+1}/{config.ddqn_max_steps}] "
            f"rate={new_pruning_rate:.4f} "
            f"metric={student_metric:.4f} "
            f"reward={reward:.4f} "
            f"comp={compression_ratio:.3f} "
            f"dbg={dbg}"
        )

        del pruned_teacher, student
        _maybe_empty_cache(device)

        state = next_state
        prev_pruning_rate = pruning_rate
        pruning_rate = new_pruning_rate

    logger.info(
        f"Interval around {r_center:.3f} best_rate={best_rate:.4f}, "
        f"best_reward={best_reward:.4f}"
    )
    return best_rate, best_reward


def run_ddqn_only(config: RLDPDConfig):
    """DDQN-only baseline: skip MAB and run one DDQN agent over [ddqn_min, ddqn_max].

    Budget = same total search budget as the full DRLPDM:
    mab_max_iters + mab_top_k * ddqn_max_steps.
    """
    os.makedirs(config.output_dir, exist_ok=True)
    logger = get_logger("DDQNOnly", os.path.join(config.output_dir, "ddqn_only_stage.log"))
    logger.info(
        f"==== DDQN-only baseline: interval=[{config.ddqn_min_pruning}, {config.ddqn_max_pruning}], "
        f"budget={config.ddqn_max_steps} ===="
    )

    teacher, student_base, tokenizer = load_teacher_student(config)
    teacher.to(config.device)

    train_ds, val_ds = build_dataset(config, tokenizer)
    loaders = build_dataloaders(
        train_ds=train_ds,
        val_ds=val_ds,
        batch_size=config.batch_size,
        eval_subset_size=config.eval_subset_size,
        score_subset_size=getattr(config, "score_subset_size", 0),
    )

    teacher.eval()
    teacher_eval = teacher_metric_cached(
        config, lambda: evaluate_student(teacher, loaders["val"], config), logger=logger
    )
    teacher_metric = teacher_eval["metric"]
    teacher_params = sum(p.numel() for p in teacher.parameters())

    from rl.baseline import compute_baseline_metric
    baseline_metric = compute_baseline_metric(
        config=config,
        teacher=teacher,
        student_base=student_base,
        train_loader=loaders["eval_subset"],
        eval_loader=loaders["val"],
        teacher_metric=teacher_metric,
        stage="ddqn",
        logger=logger,
    )

    center = 0.5 * (config.ddqn_min_pruning + config.ddqn_max_pruning)
    delta = 0.5 * (config.ddqn_max_pruning - config.ddqn_min_pruning)

    best_rate, best_reward = ddqn_search_for_interval(
        config=config,
        teacher=teacher,
        student_base=student_base,
        loaders=loaders,
        r_center=center,
        teacher_metric=teacher_metric,
        baseline_metric=baseline_metric,
        teacher_params=teacher_params,
        delta=delta,
    )

    save_path = os.path.join(config.output_dir, "ddqn_best_rate.json")
    save_json(
        {
            "best_pruning_rate": float(best_rate),
            "best_reward": float(best_reward),
            "ddqn_only": True,
            "ddqn_only_budget": int(config.ddqn_max_steps),
        },
        save_path,
    )
    logger.info(
        f"DDQN-only best rate={best_rate:.4f}, reward={best_reward:.4f}; saved {save_path}"
    )
    return best_rate, best_reward


def main():
    config = RLDPDConfig()
    from utils.seeding import set_global_seed

    set_global_seed(config.seed)
    os.makedirs(config.output_dir, exist_ok=True)
    logger = get_logger("DDQNStage", os.path.join(config.output_dir, "ddqn_stage.log"))

    # 1) 读取 MAB 结果
    mab_result_path = os.path.join(config.output_dir, "mab_top_rates.json")
    mab_res = load_json(mab_result_path)

    top_rates = mab_res["top_rates"]
    teacher_metric = mab_res["teacher_metric"]
    baseline_metric = mab_res["baseline_metric"]
    teacher_params = mab_res["teacher_params"]

    logger.info(
        f"Loaded MAB results from {mab_result_path}, "
        f"top_rates={top_rates}, teacher_metric={teacher_metric:.4f}, baseline_metric={baseline_metric:.4f}"
    )

    # 2) 加载 teacher & student、数据
    logger.info(f"===> Task: {config.task_name}, type={config.task_type}")
    logger.info("===> Loading teacher & student ...")
    teacher, student_base, tokenizer = load_teacher_student(config)
    teacher.to(config.device)

    logger.info("===> Building datasets & dataloaders ...")
    train_ds, val_ds = build_dataset(config, tokenizer)
    loaders = build_dataloaders(
        train_ds=train_ds,
        val_ds=val_ds,
        batch_size=config.batch_size,
        eval_subset_size=config.eval_subset_size,
        score_subset_size=getattr(config, "score_subset_size", 0),
    )

    # 3) 对每个 Top 剪枝率做 DDQN 搜索
    global_best_rate = None
    global_best_reward = -1e9

    for r0 in top_rates:
        best_rate, best_reward = ddqn_search_for_interval(
            config=config,
            teacher=teacher,
            student_base=student_base,
            loaders=loaders,
            r_center=r0,
            teacher_metric=teacher_metric,
            baseline_metric=baseline_metric,
            teacher_params=teacher_params,
        )

        if best_reward > global_best_reward:
            global_best_reward = best_reward
            global_best_rate = best_rate

    logger.info(
        f"Global best pruning rate after DDQN: "
        f"{global_best_rate:.4f}, reward={global_best_reward:.4f}"
    )

    save_path = os.path.join(config.output_dir, "ddqn_best_rate.json")
    save_json(
        {
            "best_pruning_rate": global_best_rate,
            "best_reward": global_best_reward,
        },
        save_path,
    )
    logger.info(f"Saved DDQN best rate to {save_path}")

if __name__ == "__main__":
    main()
