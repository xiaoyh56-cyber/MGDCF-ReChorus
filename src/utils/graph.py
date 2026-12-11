"""Sparse multiplication for a fixed, symmetric normalized adjacency."""

import torch


class _SymmetricSpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, adjacency, embedding):
        ctx.save_for_backward(adjacency)
        return torch.sparse.mm(adjacency, embedding)

    @staticmethod
    def backward(ctx, grad_output):
        (adjacency,) = ctx.saved_tensors
        # d(A X)/dX is A^T. Reusing the symmetric CSR avoids a transpose per layer.
        return None, torch.sparse.mm(adjacency, grad_output.contiguous())


def symmetric_spmm(adjacency, embedding):
    return _SymmetricSpMM.apply(adjacency, embedding)
