"""
bpa.py -- building mass functions and checking them.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

__all__ = [
    "softmax_to_bpa",
    "probs_to_bpa",
    "random_bpa",
    "validate_bpa",
    "mask_to_subset",
    "subset_to_mask",
]


def probs_to_bpa(probs: torch.Tensor, alpha: float | torch.Tensor = 0.9) -> torch.Tensor:
    """Class probabilities -> mass function on singletons plus Omega.

    Parameters
    ----------
    probs : Tensor, shape (B, N)
        Rows should sum to 1.
    alpha : float or Tensor, shape (N,) or (B, N)
        Reliability of the source, in (0, 1].  A per-class alpha is allowed.

    Returns
    -------
    Tensor, shape (B, 2^N)
        m({omega_i}) = alpha_i p_i, m(Omega) = 1 - sum_i alpha_i p_i, m(empty) = 0.
    """
    if probs.ndim != 2:
        raise ValueError(f"expected (B, N), got {tuple(probs.shape)}")
    B, N = probs.shape
    a = torch.as_tensor(alpha, dtype=probs.dtype, device=probs.device)
    sing = a * probs
    m = probs.new_zeros(B, 1 << N)
    idx = torch.tensor([1 << i for i in range(N)], device=probs.device)
    m[:, idx] = sing
    m[:, -1] += 1.0 - sing.sum(dim=1) # add, don't assign: for N = 1 the only singleton is Omega itself (index 1)
    return m


def softmax_to_bpa(logits: torch.Tensor, alpha: float | torch.Tensor = 0.9) -> torch.Tensor:
    """Classifier logits -> mass function; softmax then :func:`probs_to_bpa`."""
    return probs_to_bpa(torch.softmax(logits, dim=-1), alpha)


def random_bpa(
    N: int,
    batch: int = 1,
    n_focal: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """A random valid BPA, useful for tests and demos.

    Parameters
    ----------
    N : int
    batch : int
    n_focal : int, optional
        If given, only this many non-empty subsets carry mass (a sparse BPA);
        otherwise every non-empty subset does (a full BPA).
    """
    L = 1 << N
    m = torch.zeros(batch, L, dtype=dtype, device=device)
    if n_focal is None:
        m[:, 1:] = torch.rand(batch, L - 1, generator=generator, dtype=dtype, device=device)
    else:
        if not 1 <= n_focal <= L - 1:
            raise ValueError(f"n_focal must lie in [1, {L - 1}]")
        for b in range(batch):
            idx = torch.randperm(L - 1, generator=generator, device=device)[:n_focal] + 1
            m[b, idx] = torch.rand(n_focal, generator=generator, dtype=dtype, device=device)
    return m / m.sum(dim=1, keepdim=True)


def validate_bpa(m: torch.Tensor, atol: float = 1e-6) -> bool:
    """True if every row is a valid BPA: non-negative, m(empty) = 0, sums to 1."""
    if m.ndim == 1:
        m = m.unsqueeze(0)
    return bool(
        (m >= -atol).all()
        and (m[:, 0].abs() <= atol).all()
        and (m.sum(dim=1) - 1.0).abs().max() <= atol
    )


def mask_to_subset(mask: int, names: Optional[Sequence[str]] = None) -> str:
    """Human-readable subset for a bitmask index, e.g. 5 -> '{A, C}'."""
    if mask == 0:
        return "{}"
    items = []
    i = 0
    while mask:
        if mask & 1:
            items.append(names[i] if names is not None else f"w{i + 1}")
        mask >>= 1
        i += 1
    return "{" + ", ".join(items) + "}"


def subset_to_mask(elements: Sequence[int]) -> int:
    """Bitmask index of a subset given as 0-based element positions."""
    mask = 0
    for i in elements:
        mask |= 1 << int(i)
    return mask
