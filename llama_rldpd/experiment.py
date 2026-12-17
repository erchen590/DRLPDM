
import os
import json
import torch


from .reward import compute_reward
from .mab import evaluate_loss

from .config import LlamaRLConfig
from .loader import load_models
from .dataset import build_loader

from .mab import run_mab
from .ddqn import run_ddqn

from .pruning import prune_llama_mlp
from .distill import kd_train

from .logger import ExperimentLogger


def main():


    cfg=LlamaRLConfig()

    logger = ExperimentLogger(
        cfg.output_dir
    )

    os.makedirs(
        cfg.output_dir,
        exist_ok=True
    )

    teacher,student,tokenizer=load_models()


    loader=build_loader(
        cfg.data_path,
        tokenizer,
        cfg.batch_size
    )


    # Teacher metric

    teacher_loss=evaluate_loss(
        teacher,
        loader,
        cfg.device
    )


    teacher_metric=1/teacher_loss


    print(
        f"teacher_loss={teacher_loss:.4f}"
    )


    # MAB


    mab_top=run_mab(
        teacher,
        student,
        loader,
        cfg,
        logger
    )


    with open(
        cfg.output_dir+"/mab.json",
        "w"
    ) as f:

        json.dump(
            mab_top,
            f,
            indent=2
        )


    # DDQN


    ddqn_res=run_ddqn(
        teacher,
        student,
        loader,
        mab_top,
        cfg,
        logger,
        teacher_metric
    )

    with open(
        cfg.output_dir+"/ddqn.json",
        "w"
    ) as f:

        json.dump(
            ddqn_res,
            f,
            indent=2
        )
    best_rate=float(
        ddqn_res["best_rate"]
    )

    print(
        "\nFINAL RATE:",
        best_rate
    )

    # FINAL KD

    final_student=prune_llama_mlp(
        student,
        best_rate

    )

    kd_train(
        teacher,
        final_student,
        loader,
        cfg,
        steps=300
    )
    # FINAL EVALUATION

    final_loss=evaluate_loss(
        final_student,
        loader,
        cfg.device

    )

    final_metric=1/final_loss


    final_reward,final_debug=compute_reward(
        student_metric=final_metric,
        teacher_metric=teacher_metric,
        baseline_metric=cfg.baseline_metric,
        pruning_rate=best_rate,
        alpha=cfg.alpha,
        beta=cfg.beta

    )

    logger.add(
        stage="FINAL",
        method="DRLPDM",
        rate=float(best_rate),
        loss=float(final_loss),
        Aval=float(final_debug["Aval"]),
        lnC=float(final_debug["lnC"]),
        reward=float(final_reward)
    )
    # 保存实验表格

    logger.save_json()

    logger.save_csv()

    logger.summary()

    print(
        "FINAL KD FINISHED"
    )

    # Save model

    torch.save(

        final_student.state_dict(),

        cfg.output_dir+
        "/llama_student.pt"

    )
    with open(

        cfg.output_dir+"/final_result.json",

        "w"

    ) as f:


        json.dump(

            {

                "best_pruning_rate":
                    best_rate,

                "final_loss":
                    float(final_loss),

                "final_reward":
                    float(final_reward)

            },

            f,

            indent=2

        )

if __name__=="__main__":

    main()