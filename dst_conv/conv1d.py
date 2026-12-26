"""
conv1d.py -- DST conv1d: the 1D fixed-kernel convolutional operator.

The operator is built from two sub-networks:

  * the forward network h^N_* applies N layers of stride-2, no-padding
    1D convolutions with the kernels f0 = [1, 1] and f1 = [0, 1] to every source
    independently; the element-wise product of the leaves is the multiplication
    vector phi;
  * the subtraction network s^N applies N layers of the same kind of
    convolution to phi with s0 = [1, -1] and s1 = [0, 1], recovering the combined
    mass vector m_oplus.

Mass vectors are in bitmask order: index k is the subset whose binary expansion
is k (bit i set means omega_i belongs to the subset), so index 0 is the empty set
and index 2^N - 1 is Omega.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "DSTConv1d",
    "ForwardNetwork",
    "SubtractionNetwork",
    "dempster_normalize",
    "combine_sequential",
]


class ForwardNetwork(nn.Module):
    """Forward network h^N_* with the fixed kernels f0 = [1, 1], f1 = [0, 1].

    Input  : (B, K, 2^N) -- K mass vectors per sample, bitmask order.
    Output : (B, K, 2^N) -- the leaves of each source, ordered by path string.

    One pass covers every source, so the depth does not grow with K.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("f0", torch.tensor([1.0, 1.0]).view(1, 1, 2))
        self.register_buffer("f1", torch.tensor([0.0, 1.0]).view(1, 1, 2))

    def forward(self, x: torch.Tensor, N: int) -> torch.Tensor:
        K = x.shape[1]
        w0 = self.f0.to(device=x.device, dtype=x.dtype).repeat(K, 1, 1)
        w1 = self.f1.to(device=x.device, dtype=x.dtype).repeat(K, 1, 1)
        y = x.unsqueeze(2)                                   # (B, K, 1, 2^N)
        for _ in range(N):
            B_, C_, P_, L_ = y.shape
            yf = y.reshape(B_ * P_, C_, L_)
            g0 = F.conv1d(yf, w0, stride=2, groups=K)
            g1 = F.conv1d(yf, w1, stride=2, groups=K)
            y = torch.stack([g0, g1], dim=2).reshape(B_, C_, P_ * 2, L_ // 2)
        return y.squeeze(-1)                                 # (B, K, 2^N)


class SubtractionNetwork(nn.Module):
    """Subtraction network s^N with the fixed kernels s0 = [1, -1], s1 = [0, 1].

    Input  : (B, 2^N) -- the multiplication vector phi, in the order produced by :class:`ForwardNetwork`.
    Output : (B, 2^N) -- the combined mass vector m_oplus (unnormalized), in
             standard bitmask order.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("s0", torch.tensor([1.0, -1.0]).view(1, 1, 2))
        self.register_buffer("s1", torch.tensor([0.0, 1.0]).view(1, 1, 2))

    def forward(self, phi: torch.Tensor, N: int) -> torch.Tensor:
        w0 = self.s0.to(device=phi.device, dtype=phi.dtype)
        w1 = self.s1.to(device=phi.device, dtype=phi.dtype)
        y = phi.unsqueeze(1).unsqueeze(2)                    # (B, 1, 1, 2^N)
        for _ in range(N):
            B_, C_, P_, L_ = y.shape
            yf = y.reshape(B_ * P_, C_, L_)
            g0 = F.conv1d(yf, w0, stride=2)
            g1 = F.conv1d(yf, w1, stride=2)
            y = torch.stack([g0, g1], dim=2).reshape(B_, C_, P_ * 2, L_ // 2)
        return y.squeeze(1).squeeze(-1)                      # (B, 2^N)


def dempster_normalize(m_conj: torch.Tensor, strict: bool = True) -> torch.Tensor:
    """Dempster normalisation: m(A) = m_and(A) / (1 - kappa), m(empty) = 0.

    Differentiable, so it can sit inside a training graph.  The conflict kappa is
    ``m_conj[:, 0]``.

    The denominator is computed as the total mass left on the non-empty subsets,
    which equals 1 - kappa.  With many sources kappa is so close to 1 that the
    subtraction 1 - kappa would round to zero, while the sum keeps its precision
    however small the surviving mass is.

    Parameters
    ----------
    strict : bool
        If no mass survives, the sources are in total conflict and Dempster's
        rule is undefined, so the default raises rather than returning a silently
        meaningless vector.  The same error is raised when the surviving mass is
        too small for the dtype (about 1e-38 in float32, 1e-308 in float64).
        With ``strict=False`` nothing is raised, and such a row does not sum to 1.
    """
    m = m_conj.clone()
    m[:, 0] = 0.0
    m = torch.clamp(m, min=0.0)
    total = m.sum(dim=1, keepdim=True)
    tiny = torch.finfo(m.dtype).tiny
    if strict and bool((total < tiny).any()):
        raise RuntimeError(
            "total conflict: no mass is left on the non-empty subsets for at least "
            "one sample, or too little for this dtype; use float64, normalise after "
            "every source, or use rules.yager or rules.disjunctive"
        )
    return m / total.clamp_min(tiny)


class DSTConv1d(nn.Module):
    """DST conv1d -- exact evidence combination as a convolutional network.

    Parameters
    ----------
    N : int
        Size of the frame of discernment Omega; mass vectors have length 2^N.

    Notes
    -----
    ``forward`` returns the unnormalized conjunctive combination, the Smets
    rule, whose entry 0 is the conflict kappa.  Apply :func:`dempster_normalize`
    for Dempster's rule, or use :mod:`dst_conv.rules` for Yager, disjunctive and
    Dubois-Prade.

    Any number of sources K >= 2 is fused in a single pass, at a depth
    independent of K.

    Examples
    --------
    >>> import torch
    >>> from dst_conv import DSTConv1d, dempster_normalize
    >>> op = DSTConv1d(N=3).eval()
    >>> m = torch.rand(4, 2, 8); m[:, :, 0] = 0
    >>> m = m / m.sum(-1, keepdim=True)
    >>> m_out = dempster_normalize(op(m))
    >>> torch.allclose(m_out.sum(-1), torch.ones(4))
    True
    """

    def __init__(self, N: int) -> None:
        super().__init__()
        self.N = int(N)
        self.L = 1 << self.N
        self.forward_network = ForwardNetwork()
        self.subtraction_network = SubtractionNetwork()

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        """Combine K mass vectors.

        Parameters
        ----------
        m : Tensor, shape (B, K, 2^N)
            K mass functions per sample, in bitmask order.

        Returns
        -------
        Tensor, shape (B, 2^N)
            Unnormalized conjunctive mass; entry 0 is the conflict kappa.
        """
        if m.ndim != 3 or m.shape[-1] != self.L:
            raise ValueError(
                f"expected (B, K, {self.L}) for N={self.N}, got {tuple(m.shape)}"
            )
        if m.shape[1] < 2:
            raise ValueError("at least two sources are needed to combine")
        leaves = self.forward_network(m.contiguous(), self.N)   # (B, K, 2^N)
        phi = leaves.prod(dim=1)        # the multiplication vector
        return self.subtraction_network(phi, self.N)

    # kept as a method as well, so `op.dempster_normalize(...)` reads naturally
    dempster_normalize = staticmethod(dempster_normalize)


def combine_sequential(op: DSTConv1d, m: torch.Tensor) -> torch.Tensor:
    """Fold K sources one pair at a time.

    Included for reference and for the equivalence test; ``op(m)`` ("Conv-allone")
    computes the same thing in one pass and is what you normally want.
    """
    out = op(m[:, :2])
    for k in range(2, m.shape[1]):
        out = op(torch.stack([out, m[:, k]], dim=1))
    return out
