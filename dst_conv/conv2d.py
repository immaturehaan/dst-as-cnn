"""
conv2d.py -- DST conv2d: the 2D fixed-kernel convolutional operator.

Each layer applies the two fixed 2x2 kernels

    P = [[1, 1], [1, 0]]        J = [[0, 0], [0, 1]]

to the joint-mass matrix M = m1 m2^T at stride (2, 2) with no padding, branching
once per layer; after N layers the 2^N scalar leaves, read in path-string order,
form the combined mass vector.

This is the derivation step, not the recommended implementation: it costs
O(2^{2N}) time and space, against O(N 2^N) for :class:`~dst_conv.conv1d.DSTConv1d`.
It is useful for cross-checking the 1D operator and for the rule-specific kernel
pairs that are stated in 2D form.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DSTConv2d", "h2d"]

# The two kernels of the conjunctive rule.
P = ((1.0, 1.0), (1.0, 0.0))
J = ((0.0, 0.0), (0.0, 1.0))


def h2d(m1: torch.Tensor, m2: torch.Tensor, N: int, K0=P, K1=J) -> torch.Tensor:
    """The branching network h^N with a free kernel pair.

    Parameters
    ----------
    m1, m2 : Tensor, shape (B, 2^N)
    N      : int
    K0, K1 : 2x2 kernels for the "0" and "1" branch.  The defaults are P and J,
             which give the unnormalised conjunctive (Smets) rule; see
             :mod:`dst_conv.rules` for the disjunctive and Dubois-Prade pairs.

    Returns
    -------
    Tensor, shape (B, 2^N)
    """
    B = m1.shape[0]
    M = (m1.unsqueeze(2) * m2.unsqueeze(1)).unsqueeze(1)          # (B, 1, 2^N, 2^N)
    k0 = torch.as_tensor(K0, dtype=M.dtype, device=M.device).reshape(1, 1, 2, 2)
    k1 = torch.as_tensor(K1, dtype=M.dtype, device=M.device).reshape(1, 1, 2, 2)
    nodes = [(M, "")]
    for _ in range(N):
        nxt = []
        for Mn, path in nodes:
            nxt.append((F.conv2d(Mn, k0, stride=2), "0" + path))
            nxt.append((F.conv2d(Mn, k1, stride=2), "1" + path))
        nodes = nxt
    nodes.sort(key=lambda t: t[1])
    return torch.cat([Mn.reshape(B, 1) for Mn, _ in nodes], dim=1)


class DSTConv2d(nn.Module):
    """DST conv2d -- the 2D operator over the joint-mass matrix.

    Parameters
    ----------
    N : int
        Size of the frame of discernment; mass vectors have length 2^N.

    Examples
    --------
    >>> import torch
    >>> from dst_conv import DSTConv2d
    >>> op = DSTConv2d(N=3).eval()
    >>> m = torch.rand(2, 2, 8); m[:, :, 0] = 0
    >>> m = m / m.sum(-1, keepdim=True)
    >>> op(m).shape
    torch.Size([2, 8])
    """

    def __init__(self, N: int) -> None:
        super().__init__()
        self.N = int(N)
        self.L = 1 << self.N

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        """Combine two mass vectors, given as (B, 2, 2^N).

        Returns the unnormalised conjunctive mass, shape (B, 2^N), matching
        :class:`~dst_conv.conv1d.DSTConv1d` to floating-point precision.
        """
        if m.ndim != 3 or m.shape[1] != 2 or m.shape[-1] != self.L:
            raise ValueError(
                f"expected (B, 2, {self.L}) for N={self.N}, got {tuple(m.shape)}"
            )
        return h2d(m[:, 0], m[:, 1], self.N)
