"""
Wanda-style structured pruning for BART
根据 weight * activation 的重要性进行剪枝
"""

import torch
import torch.nn as nn
import copy


def compute_wanda_importance(weight, act_abs_mean):
    """
    Wanda importance = |weight| * activation_abs_mean
    weight: [out_features, in_features]
    act_abs_mean: [in_features]
    返回: [out_features] 每个输出通道的重要性
    """
    # 对每个输出神经元，计算其与输入激活的加权重要性
    importance = (weight.abs() * act_abs_mean.unsqueeze(0)).sum(dim=1)  # [out_features]
    return importance


def prune_linear_wanda(linear, act_abs_mean, prune_ratio):
    """
    根据 Wanda 重要性剪枝 Linear 层的输出神经元
    """
    weight = linear.weight.data  # [out, in]

    if act_abs_mean is None or act_abs_mean.numel() == 0:
        # 没有激活统计，回退到 magnitude pruning
        importance = weight.abs().sum(dim=1)
    else:
        if act_abs_mean.shape[0] != weight.shape[1]:
            importance = weight.abs().sum(dim=1)
        else:
            importance = compute_wanda_importance(weight, act_abs_mean.to(weight.device))

    out_features = weight.shape[0]
    n_keep = max(1, int(out_features * (1 - prune_ratio)))

    # 保留重要性最高的神经元
    _, keep_indices = torch.topk(importance, n_keep, largest=True)
    keep_indices = keep_indices.sort().values

    new_linear = nn.Linear(weight.shape[1], n_keep, bias=(linear.bias is not None))
    new_linear.weight.data = weight[keep_indices, :]
    if linear.bias is not None:
        new_linear.bias.data = linear.bias.data[keep_indices]

    return new_linear, keep_indices


def prune_linear_input(linear, keep_indices):
    """剪枝 Linear 层的输入维度"""
    weight = linear.weight.data  # [out, in]
    new_in = keep_indices.shape[0]

    new_linear = nn.Linear(new_in, weight.shape[0], bias=(linear.bias is not None))
    new_linear.weight.data = weight[:, keep_indices]
    if linear.bias is not None:
        new_linear.bias.data = linear.bias.data.clone()

    return new_linear


def structured_prune_bart_wanda(model, pruning_rate, stats):
    """
    使用 Wanda 重要性对 BART 进行结构化剪枝

    Args:
        model: BART model
        pruning_rate: 剪枝比例 (0-1)
        stats: collect_wanda_stats_bart 返回的激活统计
    """
    model = copy.deepcopy(model)

    encoder_attn_stats = stats.get("encoder_attn", {})
    encoder_ffn_stats = stats.get("encoder_ffn", {})
    decoder_attn_stats = stats.get("decoder_attn", {})
    decoder_ffn_stats = stats.get("decoder_ffn", {})

    # 获取 encoder 和 decoder
    if hasattr(model, "model"):
        encoder = model.model.encoder
        decoder = model.model.decoder
    else:
        encoder = getattr(model, "encoder", None)
        decoder = getattr(model, "decoder", None)

    # 剪枝 encoder
    if encoder is not None and hasattr(encoder, "layers"):
        for i, layer in enumerate(encoder.layers):
            act_stats = encoder_ffn_stats.get(i, None)

            # 剪枝 FFN
            if hasattr(layer, "fc1") and hasattr(layer, "fc2"):
                fc1 = layer.fc1
                fc2 = layer.fc2

                # fc1: [intermediate, hidden] -> 剪枝 intermediate
                new_fc1, keep_idx = prune_linear_wanda(fc1, act_stats, pruning_rate)
                layer.fc1 = new_fc1

                # fc2: [hidden, intermediate] -> 剪枝 input
                layer.fc2 = prune_linear_input(fc2, keep_idx)

    # 剪枝 decoder
    if decoder is not None and hasattr(decoder, "layers"):
        for i, layer in enumerate(decoder.layers):
            act_stats = decoder_ffn_stats.get(i, None)

            # 剪枝 FFN
            if hasattr(layer, "fc1") and hasattr(layer, "fc2"):
                fc1 = layer.fc1
                fc2 = layer.fc2

                new_fc1, keep_idx = prune_linear_wanda(fc1, act_stats, pruning_rate)
                layer.fc1 = new_fc1
                layer.fc2 = prune_linear_input(fc2, keep_idx)

    return model
