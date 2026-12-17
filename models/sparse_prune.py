"""
Sparse pruning: 非结构化稀疏剪枝（作为 upper bound 参考）
"""

import torch
import copy


def sparse_prune_student_magnitude(model, sparsity):
    """
    基于权重幅度的非结构化稀疏剪枝
    直接将小权重置零

    Returns:
        pruned_model, nnz_ratio (非零比例)
    """
    model = copy.deepcopy(model)

    total_params = 0
    total_nonzero = 0

    for name, param in model.named_parameters():
        if "weight" in name and param.dim() >= 2:
            # 计算阈值
            flat = param.data.abs().flatten()
            k = int(flat.numel() * sparsity)
            if k > 0 and k < flat.numel():
                threshold = torch.topk(flat, k, largest=False).values.max()
                mask = param.data.abs() > threshold
                param.data *= mask.float()

            total_params += param.numel()
            total_nonzero += (param.data != 0).sum().item()

    nnz_ratio = total_nonzero / max(1, total_params)
    print(f"[Sparse] sparsity={sparsity:.2f}, actual_nnz_ratio={nnz_ratio:.4f}")

    return model, nnz_ratio
