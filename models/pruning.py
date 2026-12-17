from typing import List
import copy
import torch
import torch.nn as nn

# Common helpers
def _count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

def _topk_keep(scores: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    """
    Return indices to KEEP (sorted ascending).
    """
    n = scores.numel()
    k = max(1, int(n * keep_ratio))
    _, keep = torch.topk(scores, k=k, largest=True, sorted=True)
    keep, _ = torch.sort(keep)
    return keep

def _prune_linear_out_rows(linear: nn.Linear, row_idx: torch.Tensor) -> nn.Linear:
    """
    Keep selected output rows (out_features).
    """
    w = linear.weight.data
    b = linear.bias.data if linear.bias is not None else None
    new = nn.Linear(w.size(1), row_idx.numel(), bias=(b is not None))
    new.weight.data = w[row_idx, :].clone()
    if b is not None:
        new.bias.data = b[row_idx].clone()
    return new

def _prune_linear_in_cols(linear: nn.Linear, col_idx: torch.Tensor) -> nn.Linear:
    """
    Keep selected input cols (in_features).
    """
    w = linear.weight.data
    b = linear.bias.data if linear.bias is not None else None
    new = nn.Linear(col_idx.numel(), w.size(0), bias=(b is not None))
    new.weight.data = w[:, col_idx].clone()
    if b is not None:
        new.bias.data = b.clone()
    return new

# BERT pruning helpers
def l1_head_importance_bert(attention_layer: nn.Module) -> torch.Tensor:
    """
    Use output projection L1 as head importance proxy.
    """
    dense = attention_layer.output.dense
    weight = dense.weight.data
    num_heads = attention_layer.self.num_attention_heads
    head_dim = weight.size(0) // num_heads
    scores = []
    for h in range(num_heads):
        start = h * head_dim
        end = (h + 1) * head_dim
        scores.append(weight[start:end, :].abs().sum())
    return torch.stack(scores)

def l1_ffn_neuron_importance_bert(intermediate_layer: nn.Module, output_layer: nn.Module) -> torch.Tensor:
    w_int = intermediate_layer.dense.weight.data
    w_out = output_layer.dense.weight.data
    int_scores = w_int.abs().sum(dim=1)
    out_scores = w_out.abs().sum(dim=0)
    return int_scores + out_scores

def structured_prune_bert(model: nn.Module, global_pruning_rate: float) -> nn.Module:
    """
    Structured prune BERT:
      - prune attention heads (by slicing Q/K/V out rows and output dense input cols)
      - prune FFN intermediate neurons
    """
    pruned_model = copy.deepcopy(model)
    if not hasattr(pruned_model, "bert"):
        raise AttributeError("structured_prune_bert expects a BERT-style model with .bert")

    encoder = pruned_model.bert.encoder
    for layer in encoder.layer:
        attn = layer.attention.self
        out_proj = layer.attention.output.dense
        head_dim = attn.attention_head_size

        head_scores = l1_head_importance_bert(layer.attention)
        keep_heads = _topk_keep(head_scores, keep_ratio=(1.0 - global_pruning_rate)).cpu().tolist()
        keep_heads.sort()

        idx = []
        for h in keep_heads:
            idx.extend(range(h * head_dim, (h + 1) * head_dim))
        idx = torch.tensor(idx, dtype=torch.long, device=out_proj.weight.device)

        attn.query = _prune_linear_out_rows(attn.query, idx)
        attn.key = _prune_linear_out_rows(attn.key, idx)
        attn.value = _prune_linear_out_rows(attn.value, idx)

        attn.num_attention_heads = len(keep_heads)
        attn.all_head_size = len(keep_heads) * head_dim

        layer.attention.output.dense = _prune_linear_in_cols(out_proj, idx)

        inter = layer.intermediate
        ffn_out = layer.output

        ffn_scores = l1_ffn_neuron_importance_bert(inter, ffn_out)
        keep_n = _topk_keep(ffn_scores, keep_ratio=(1.0 - global_pruning_rate)).to(out_proj.weight.device)

        inter.dense = _prune_linear_out_rows(inter.dense, keep_n)
        ffn_out.dense = _prune_linear_in_cols(ffn_out.dense, keep_n)

    return pruned_model

# BART pruning helpers
def l1_head_importance_bart(attn: nn.Module) -> torch.Tensor:
    """
    Use out_proj weight columns per head as head score proxy.
    out_proj: [embed_dim, embed_dim] in HF BartAttention (Linear)
    """
    out_w = attn.out_proj.weight.data
    num_heads = int(attn.num_heads)
    head_dim = int(attn.head_dim)

    scores = []
    for h in range(num_heads):
        start = h * head_dim
        end = (h + 1) * head_dim
        scores.append(out_w[:, start:end].abs().sum())
    return torch.stack(scores)

def l1_ffn_neuron_importance_bart(fc1: nn.Linear, fc2: nn.Linear) -> torch.Tensor:
    """
    fc1: [intermediate, embed_dim]
    fc2: [embed_dim, intermediate]
    """
    w1 = fc1.weight.data
    w2 = fc2.weight.data
    s1 = w1.abs().sum(dim=1)  # per intermediate neuron
    s2 = w2.abs().sum(dim=0)  # per intermediate neuron
    return s1 + s2

def _bart_keep_head_indices(keep_heads: List[int], head_dim: int, device) -> torch.Tensor:
    idx = []
    for h in keep_heads:
        idx.extend(range(h * head_dim, (h + 1) * head_dim))
    return torch.tensor(idx, dtype=torch.long, device=device)

def _prune_bart_attention(attn: nn.Module, global_pruning_rate: float):
    """
    Works for BartAttention (HF):
      q_proj, k_proj, v_proj: Linear(embed_dim -> embed_dim)
      out_proj: Linear(embed_dim -> embed_dim)
    We prune along the per-head subspace in the output dimension.
    """
    num_heads = int(attn.num_heads)
    head_dim = int(attn.head_dim)

    scores = l1_head_importance_bart(attn)
    keep_heads = _topk_keep(scores, keep_ratio=(1.0 - global_pruning_rate)).cpu().tolist()
    keep_heads.sort()

    device = attn.out_proj.weight.device
    idx = _bart_keep_head_indices(keep_heads, head_dim, device)

    # prune Q/K/V output rows and out_proj input cols
    attn.q_proj = _prune_linear_out_rows(attn.q_proj, idx)
    attn.k_proj = _prune_linear_out_rows(attn.k_proj, idx)
    attn.v_proj = _prune_linear_out_rows(attn.v_proj, idx)
    attn.out_proj = _prune_linear_in_cols(attn.out_proj, idx)

    attn.num_heads = len(keep_heads)
    # For BartAttention, embed_dim is usually fixed; but after structured prune,
    # we set it to match kept subspace size.
    attn.embed_dim = len(keep_heads) * head_dim

def _prune_bart_ffn(layer: nn.Module, global_pruning_rate: float):
    fc1 = layer.fc1
    fc2 = layer.fc2
    scores = l1_ffn_neuron_importance_bart(fc1, fc2)
    keep = _topk_keep(scores, keep_ratio=(1.0 - global_pruning_rate)).to(fc1.weight.device)

    layer.fc1 = _prune_linear_out_rows(fc1, keep)
    layer.fc2 = _prune_linear_in_cols(fc2, keep)

def structured_prune_bart(model: nn.Module, global_pruning_rate: float) -> nn.Module:
    """
    Structured prune BART:
      - encoder self-attn heads + encoder ffn neurons
      - decoder self-attn heads + decoder cross-attn heads + decoder ffn neurons
    """
    pruned = copy.deepcopy(model)
    if not hasattr(pruned, "model"):
        raise AttributeError("structured_prune_bart expects a BART-style model with .model")

    enc_layers = pruned.model.encoder.layers
    dec_layers = pruned.model.decoder.layers

    for layer in enc_layers:
        _prune_bart_attention(layer.self_attn, global_pruning_rate)
        _prune_bart_ffn(layer, global_pruning_rate)

    for layer in dec_layers:
        _prune_bart_attention(layer.self_attn, global_pruning_rate)
        if hasattr(layer, "encoder_attn") and layer.encoder_attn is not None:
            _prune_bart_attention(layer.encoder_attn, global_pruning_rate)
        _prune_bart_ffn(layer, global_pruning_rate)

    return pruned

# GPT2 / CodeGen / GPT-J (decoder-only) MLP pruning
def _is_conv1d(m: nn.Module) -> bool:
    # GPT2 uses transformers.models.gpt2.modeling_gpt2.Conv1D
    return m.__class__.__name__.lower() == "conv1d"

def _conv1d_prune_out(m: nn.Module, out_idx: torch.Tensor) -> nn.Module:
    """
    Conv1D in GPT2: weight shape [in_dim, out_dim]
    Prune output dimension -> keep columns.
    """
    w = m.weight.data  # [in, out]
    b = m.bias.data if getattr(m, "bias", None) is not None else None
    in_dim, _ = w.shape
    out_dim = out_idx.numel()

    new = m.__class__(out_dim, in_dim)  # Conv1D(nf, nx)
    new.weight.data = w[:, out_idx].clone()
    if b is not None:
        new.bias.data = b[out_idx].clone()
    return new

def _conv1d_prune_in(m: nn.Module, in_idx: torch.Tensor) -> nn.Module:
    """
    Prune input dimension -> keep rows.
    """
    w = m.weight.data  # [in, out]
    b = m.bias.data if getattr(m, "bias", None) is not None else None
    _, out_dim = w.shape
    in_dim = in_idx.numel()

    new = m.__class__(out_dim, in_dim)  # Conv1D(nf, nx)
    new.weight.data = w[in_idx, :].clone()
    if b is not None:
        new.bias.data = b.clone()
    return new

def _linear_prune_out(m: nn.Linear, out_idx: torch.Tensor) -> nn.Linear:
    w = m.weight.data
    b = m.bias.data if m.bias is not None else None
    new = nn.Linear(w.size(1), out_idx.numel(), bias=(b is not None))
    new.weight.data = w[out_idx, :].clone()
    if b is not None:
        new.bias.data = b[out_idx].clone()
    return new

def _linear_prune_in(m: nn.Linear, in_idx: torch.Tensor) -> nn.Linear:
    w = m.weight.data
    b = m.bias.data if m.bias is not None else None
    new = nn.Linear(in_idx.numel(), w.size(0), bias=(b is not None))
    new.weight.data = w[:, in_idx].clone()
    if b is not None:
        new.bias.data = b.clone()
    return new

def _prune_decoder_mlp_block(block: nn.Module, global_pruning_rate: float):
    """
    Support both GPT2-style and CodeGen/GPT-J style MLP:
      - GPT2: block.mlp.c_fc (Conv1D) and block.mlp.c_proj (Conv1D)
      - CodeGen/GPT-J: block.mlp.fc_in (Linear) and block.mlp.fc_out (Linear)
    """
    if not hasattr(block, "mlp"):
        return
    mlp = block.mlp
    keep_ratio = (1.0 - global_pruning_rate)

    if hasattr(mlp, "c_fc") and hasattr(mlp, "c_proj"):
        c_fc = mlp.c_fc
        c_proj = mlp.c_proj

        w_fc = c_fc.weight.data
        w_pr = c_proj.weight.data
        score_fc = w_fc.abs().sum(dim=0)  # [inter]
        score_pr = w_pr.abs().sum(dim=1)  # [inter]
        scores = score_fc + score_pr

        keep = _topk_keep(scores, keep_ratio=keep_ratio).to(w_fc.device)

        mlp.c_fc = _conv1d_prune_out(c_fc, keep) if _is_conv1d(c_fc) else _linear_prune_out(c_fc, keep)
        mlp.c_proj = _conv1d_prune_in(c_proj, keep) if _is_conv1d(c_proj) else _linear_prune_in(c_proj, keep)
        return

    if hasattr(mlp, "fc_in") and hasattr(mlp, "fc_out"):
        fc_in = mlp.fc_in
        fc_out = mlp.fc_out

        w_in = fc_in.weight.data   # [inter, hidden]
        w_out = fc_out.weight.data # [hidden, inter]
        scores = w_in.abs().sum(dim=1) + w_out.abs().sum(dim=0)  # [inter]
        keep = _topk_keep(scores, keep_ratio=keep_ratio).to(w_in.device)

        mlp.fc_in = _linear_prune_out(fc_in, keep)
        mlp.fc_out = _linear_prune_in(fc_out, keep)
        return

    # fallback: do nothing

def structured_prune_decoder_only(model: nn.Module, global_pruning_rate: float) -> nn.Module:
    """
    Structured prune decoder-only models:
    prune only MLP intermediate neurons for safety with residual path.
    """
    pruned = copy.deepcopy(model)

    blocks = None
    if hasattr(pruned, "transformer") and hasattr(pruned.transformer, "h"):
        blocks = pruned.transformer.h
    elif hasattr(pruned, "model") and hasattr(pruned.model, "decoder") and hasattr(pruned.model.decoder, "layers"):
        blocks = pruned.model.decoder.layers

    if blocks is None:
        raise ValueError(f"decoder-only pruning: unsupported model structure: {pruned.__class__.__name__}")

    for blk in blocks:
        _prune_decoder_mlp_block(blk, global_pruning_rate)

    return pruned

# Unified entry (no alias override!)
def structured_prune_model(model: nn.Module, global_pruning_rate: float) -> nn.Module:
    """
    Unified entry for structured pruning across architectures.
    """
    name = model.__class__.__name__.lower()

    # BERT-like
    if hasattr(model, "bert"):
        return structured_prune_bert(model, global_pruning_rate)

    # BART-like seq2seq
    if ("bart" in name) or (hasattr(model, "model") and hasattr(model.model, "encoder") and hasattr(model.model, "decoder")):
        return structured_prune_bart(model, global_pruning_rate)

    # decoder-only
    if ("gpt2" in name) or ("codegen" in name) or ("gptj" in name) or (hasattr(model, "transformer") and hasattr(model.transformer, "h")):
        return structured_prune_decoder_only(model, global_pruning_rate)

    raise ValueError(f"structured_prune_model: unsupported model type: {model.__class__.__name__}")

structured_prune_entry = structured_prune_model
