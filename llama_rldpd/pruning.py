import copy
import torch
import torch.nn as nn


def prune_linear_out(
        layer,
        idx
):


    new=nn.Linear(
        layer.in_features,
        len(idx),
        bias=False
    )


    new.weight.data = (
        layer.weight.data[idx]
        .clone()
    )


    return new


def prune_linear_in(
        layer,
        idx
):


    new=nn.Linear(
        len(idx),
        layer.out_features,
        bias=False
    )


    new.weight.data = (
        layer.weight.data[:,idx]
        .clone()
    )


    return new


def prune_llama_mlp(
        model,
        pruning_rate
):


    model=copy.deepcopy(model)


    keep_ratio=1-pruning_rate


    for layer in model.model.layers:


        mlp=layer.mlp


        score=(

            mlp.gate_proj.weight.abs()
            .sum(dim=1)

            +

            mlp.up_proj.weight.abs()
            .sum(dim=1)

        )


        keep_num=max(
            1,
            int(
                score.numel()
                *
                keep_ratio
            )
        )


        idx=torch.topk(
            score,
            keep_num
        ).indices


        idx=torch.sort(idx).values


        mlp.gate_proj = prune_linear_out(
            mlp.gate_proj,
            idx
        )


        mlp.up_proj = prune_linear_out(
            mlp.up_proj,
            idx
        )


        mlp.down_proj = prune_linear_in(
            mlp.down_proj,
            idx
        )


    return model