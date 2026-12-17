import json
import torch

from .pruning import prune_llama_mlp
from .reward import compute_reward
from .distill import kd_train


def evaluate_loss(
        model,
        loader,
        device="cuda"
):

    model.eval()

    losses=[]

    with torch.no_grad():

        for batch in loader:

            ids=batch["input_ids"].to(device)

            labels=batch["labels"].to(device)


            out=model(
                input_ids=ids,
                labels=labels
            )


            losses.append(
                out.loss.item()
            )


    return sum(losses)/len(losses)


def run_mab(
        teacher,
        student,
        loader,
        cfg,
        logger
):


    print("\n========== MAB START ==========")


    teacher_loss=evaluate_loss(
        teacher,
        loader,
        cfg.device
    )


    teacher_metric=1/teacher_loss

    # baseline metric


    baseline_metric = cfg.baseline_metric

    print(
        f"teacher_loss={teacher_loss:.4f} "
        f"baseline_metric={cfg.baseline_metric:.6f}"
    )

    results=[]


    for rate in cfg.candidate_rates:


        print(
            f"[MAB] test pruning={rate}"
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

        reward,debug = compute_reward(
            metric,
            teacher_metric,
            baseline_metric,
            rate,
            cfg.alpha,
            cfg.beta
        )
        logger.add(

            stage="MAB",

            method="fixed",

            rate=float(rate),

            loss=float(loss),

            Aval=float(debug["Aval"]),

            lnC=float(debug["lnC"]),

            reward=float(reward)

        )
        print(
            f"rate={float(rate):.2f} "
            f"loss={loss:.4f} "
            f"Aval={debug['Aval']:.4f} "
            f"lnC={debug['lnC']:.4f} "
            f"reward={reward:.4f}"
        )


        results.append(
            {
                "rate": float(rate),
                "loss": float(loss),
                "reward": float(reward),
                "Aval": float(debug["Aval"]),
                "lnC": float(debug["lnC"])
            }
        )

        del pruned

        torch.cuda.empty_cache()


    results=sorted(
        results,
        key=lambda x:x["reward"],
        reverse=True
    )


    topk=results[:1]


    print(
        "MAB Top:",
        topk
    )


    return topk