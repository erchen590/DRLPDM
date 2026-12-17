import torch

from .pruning import prune_llama_mlp
from .reward import compute_reward
from .distill import kd_train
from .mab import evaluate_loss

from .state import build_state
from .ddqn_agent import DDQNAgent


def run_ddqn(
    teacher,
    student,
    loader,
    mab_top,
    cfg,
    logger,
    teacher_metric
):
    print("\n========== DDQN START ==========")

    baseline_metric = cfg.baseline_metric

    current_rate = float(
        mab_top[0]["rate"]
    )
    print(
        f"[DDQN] init rate={current_rate}"
    )
    previous_rate=current_rate

    previous_reward = -999

    agent=DDQNAgent(
        cfg.device
    )


    best_rate=current_rate

    best_reward=-999


    for step in range(
        cfg.ddqn_steps
    ):


        compression=1/(1-current_rate)


        state=build_state(

            current_rate,

            previous_rate,

            teacher_metric,

            compression,

            step,

            cfg.ddqn_steps

        )


        action_id=agent.select_action(
            state
        )


        delta=agent.actions[action_id]


        rate=current_rate+delta


        rate=max(
            0.2,
            min(
                0.8,
                rate
            )
        )


        print(
            f"[DDQN] step={step} "
            f"rate={rate:.3f}"
        )


        pruned=prune_llama_mlp(

            student,

            rate

        )


        kd_train(

            teacher,

            pruned,

            loader,

            cfg,

            steps=30

        )


        loss=evaluate_loss(

            pruned,

            loader,

            cfg.device

        )


        metric=1/loss
        reward, debug = compute_reward(

            student_metric=metric,

            teacher_metric=teacher_metric,

            baseline_metric=cfg.baseline_metric,

            pruning_rate=rate,

            alpha=cfg.alpha,

            beta=cfg.beta

        )

        next_state=build_state(

            rate,

            current_rate,

            metric,

            1/(1-rate),

            step+1,

            cfg.ddqn_steps

        )


        done=(
            step ==
            cfg.ddqn_steps-1
        )
        # greedy correction
        if reward < previous_reward:

            print(
                "Reject worse action"
            )
            rate = current_rate
            reward = previous_reward

        else:
            previous_reward = reward
        print(
            f"loss={loss:.4f} "
            f"Aval={debug['Aval']:.4f} "
            f"lnC={debug['lnC']:.4f} "
            f"reward={reward:.4f}"
        )

        logger.add(

            stage="DDQN",

            method="DDQN",

            rate=float(rate),

            loss=float(loss),

            Aval=float(debug["Aval"]),

            lnC=float(debug["lnC"]),

            reward=float(reward)

        )
        agent.push(

            state,

            action_id,

            reward,

            next_state,

            done

        )


        agent.update()


        if reward>best_reward:

            best_reward=reward

            best_rate=rate


        previous_rate=current_rate

        current_rate=rate


        if step%5==0:
            agent.update_target()
            agent.decay_epsilon()

        del pruned

        torch.cuda.empty_cache()


    print(
        "DDQN best rate:",
        best_rate
    )


    return {

        "best_rate":float(best_rate),

        "reward":float(best_reward)

    }