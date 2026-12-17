"""
Wanda: Pruning by Weights and Activations
收集激活值统计，用于重要性评估
"""

import torch
from collections import defaultdict


def collect_wanda_stats_bart(model, dataloader, device="cuda", num_batches=16):
    """
    收集 BART 模型各层的激活值统计信息
    返回每层的 input activation 的平均绝对值
    """
    model = model.to(device)
    model.eval()

    stats = {
        "encoder_attn": defaultdict(list),  # layer_idx -> list of abs_mean tensors
        "encoder_ffn": defaultdict(list),
        "decoder_attn": defaultdict(list),
        "decoder_ffn": defaultdict(list),
    }

    hooks = []

    def make_hook(layer_idx, module_type):
        def hook(module, input, output):
            if len(input) > 0 and input[0] is not None:
                x = input[0].detach()
                # 计算每个隐藏维度的平均绝对值
                abs_mean = x.abs().mean(dim=(0, 1))  # [hidden_dim]
                stats[module_type][layer_idx].append(abs_mean.cpu())

        return hook

    # 注册 encoder hooks
    if hasattr(model, "model") and hasattr(model.model, "encoder"):
        encoder = model.model.encoder
    elif hasattr(model, "encoder"):
        encoder = model.encoder
    else:
        encoder = None

    if encoder is not None and hasattr(encoder, "layers"):
        for i, layer in enumerate(encoder.layers):
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "q_proj"):
                hooks.append(layer.self_attn.q_proj.register_forward_hook(
                    make_hook(i, "encoder_attn")))
            if hasattr(layer, "fc1"):
                hooks.append(layer.fc1.register_forward_hook(
                    make_hook(i, "encoder_ffn")))

    # 注册 decoder hooks
    if hasattr(model, "model") and hasattr(model.model, "decoder"):
        decoder = model.model.decoder
    elif hasattr(model, "decoder"):
        decoder = model.decoder
    else:
        decoder = None

    if decoder is not None and hasattr(decoder, "layers"):
        for i, layer in enumerate(decoder.layers):
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "q_proj"):
                hooks.append(layer.self_attn.q_proj.register_forward_hook(
                    make_hook(i, "decoder_attn")))
            if hasattr(layer, "fc1"):
                hooks.append(layer.fc1.register_forward_hook(
                    make_hook(i, "decoder_ffn")))

    # 前向传播收集统计
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= num_batches:
                break

            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

            try:
                model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask"),
                    labels=batch.get("labels"),
                )
            except Exception as e:
                print(f"[Wanda] batch {batch_idx} failed: {e}")
                continue

    # 移除 hooks
    for h in hooks:
        h.remove()

    # 聚合统计：取平均
    aggregated = {}
    for module_type, layer_dict in stats.items():
        aggregated[module_type] = {}
        for layer_idx, tensor_list in layer_dict.items():
            if len(tensor_list) > 0:
                stacked = torch.stack(tensor_list, dim=0)
                aggregated[module_type][layer_idx] = stacked.mean(dim=0)  # [hidden_dim]

    print(f"[Wanda] Collected stats from {num_batches} batches")
    print(f"[Wanda] encoder_attn layers: {list(aggregated.get('encoder_attn', {}).keys())}")
    print(f"[Wanda] decoder_attn layers: {list(aggregated.get('decoder_attn', {}).keys())}")

    return aggregated
