"""
AlphaPruning: 基于层重要性自适应分配剪枝率
浅层剪更多，深层剪更少（或反过来，根据 alpha 曲线）
"""

import torch
import torch.nn as nn
import copy
import math


def allocate_layer_pruning_rates_bart(model, target_rate, alpha=0.5):
    """
    为 BART 的每层分配不同的剪枝率
    使用指数衰减：浅层剪更多，深层剪更少

    Args:
        model: BART model
        target_rate: 目标总体剪枝率
        alpha: 控制分配曲线的参数

    Returns:
        dict: {layer_type: {layer_idx: prune_rate}}
    """
    # 获取层数
    if hasattr(model, "model"):
        n_encoder = len(model.model.encoder.layers)
        n_decoder = len(model.model.decoder.layers)
    else:
        n_encoder = len(model.encoder.layers) if hasattr(model, "encoder") else 0
        n_decoder = len(model.decoder.layers) if hasattr(model, "decoder") else 0

    total_layers = n_encoder + n_decoder

    layer_rates = {
        "encoder": {},
        "decoder": {},
    }

    # 使用 cosine 曲线分配：浅层高，深层低
    for i in range(n_encoder):
        # 越靠近输入，剪枝率越高
        ratio = i / max(1, n_encoder - 1)
        rate = target_rate * (1 + alpha * math.cos(math.pi * ratio)) / (1 + alpha)
        rate = max(0.1, min(0.9, rate))  # clamp
        layer_rates["encoder"][i] = rate

    for i in range(n_decoder):
        ratio = i / max(1, n_decoder - 1)
        rate = target_rate * (1 + alpha * math.cos(math.pi * ratio)) / (1 + alpha)
        rate = max(0.1, min(0.9, rate))
        layer_rates["decoder"][i] = rate

    print(f"[AlphaPruning] target_rate={target_rate}, alpha={alpha}")
    print(f"[AlphaPruning] encoder rates: {layer_rates['encoder']}")
    print(f"[AlphaPruning] decoder rates: {layer_rates['decoder']}")

    return layer_rates


def structured_prune_bart_layerwise(model, layer_rates):
    """
    按层不同剪枝率进行结构化剪枝
    """
    model = copy.deepcopy(model)

    encoder_rates = layer_rates.get("encoder", {})
    decoder_rates = layer_rates.get("decoder", {})

    if hasattr(model, "model"):
        encoder = model.model.encoder
        decoder = model.model.decoder
    else:
        encoder = getattr(model, "encoder", None)
        decoder = getattr(model, "decoder", None)

    def prune_ffn(layer, rate):
        if not hasattr(layer, "fc1") or not hasattr(layer, "fc2"):
            return

        fc1 = layer.fc1
        fc2 = layer.fc2

        intermediate_size = fc1.out_features
        n_keep = max(1, int(intermediate_size * (1 - rate)))

        # Magnitude-based pruning
        importance = fc1.weight.data.abs().sum(dim=1)
        _, keep_idx = torch.topk(importance, n_keep, largest=True)
        keep_idx = keep_idx.sort().values

        # 剪枝 fc1 output
        new_fc1 = nn.Linear(fc1.in_features, n_keep, bias=(fc1.bias is not None))
        new_fc1.weight.data = fc1.weight.data[keep_idx, :]
        if fc1.bias is not None:
            new_fc1.bias.data = fc1.bias.data[keep_idx]
        layer.fc1 = new_fc1

        # 剪枝 fc2 input
        new_fc2 = nn.Linear(n_keep, fc2.out_features, bias=(fc2.bias is not None))
        new_fc2.weight.data = fc2.weight.data[:, keep_idx]
        if fc2.bias is not None:
            new_fc2.bias.data = fc2.bias.data.clone()
        layer.fc2 = new_fc2

    # 剪枝 encoder
    if encoder is not None and hasattr(encoder, "layers"):
        for i, layer in enumerate(encoder.layers):
            rate = encoder_rates.get(i, 0.5)
            prune_ffn(layer, rate)

    # 剪枝 decoder
    if decoder is not None and hasattr(decoder, "layers"):
        for i, layer in enumerate(decoder.layers):
            rate = decoder_rates.get(i, 0.5)
            prune_ffn(layer, rate)

    return model
