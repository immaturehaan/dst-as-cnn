"""
decision.py -- turning a combined mass function into a decision.

The full pignistic transform spreads the mass of every subset evenly over its
elements,

    BetP(omega_i) = sum_{A : omega_i in A} m(A) / |A| ,

so it accounts for all 2^N subsets, not only the singletons.  Used as the common
decision rule when several rules are compared, since they put
mass on different parts of the power set and a decision taken on the singletons
alone would not be comparable across them.
"""

from __future__ import annotations

from typing import Tuple

import torch

__all__ = ["pignistic_tables", "pignistic", "decide"]


def pignistic_tables(N: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute (card, bits): card[k] = |A_k| (>= 1) and bits[k, i] = 1 iff omega_i in A_k."""
    L = 1 << N
    idx = torch.arange(L)
    card = torch.zeros(L)
    x = idx.clone()
    while int(x.max()) > 0:
        card += (x & 1).float()
        x = x >> 1
    card = card.clamp_min(1.0)                       # the empty set: avoid 0/0
    bits = torch.zeros(L, N)
    for i in range(N):
        bits[:, i] = ((idx >> i) & 1).float()
    return card, bits


def pignistic(m: torch.Tensor, N: int | None = None) -> torch.Tensor:
    """Full pignistic transform of a mass function.

    Parameters
    ----------
    m : Tensor, shape (B, 2^N) or (2^N,)
        A normalised mass function (m(empty) = 0).
    N : int, optional
        Inferred from the length of m when omitted.

    Returns
    -------
    Tensor, shape (B, N)
        BetP; each row sums to 1 when m does.
    """
    squeeze = m.ndim == 1
    if squeeze:
        m = m.unsqueeze(0)
    L = m.shape[-1]
    N = int(L.bit_length() - 1) if N is None else int(N)
    if 1 << N != L:
        raise ValueError(f"length {L} is not 2^{N}")
    card, bits = pignistic_tables(N)
    card = card.to(device=m.device, dtype=m.dtype)
    bits = bits.to(device=m.device, dtype=m.dtype)
    betp = (m / card.unsqueeze(0)) @ bits
    return betp.squeeze(0) if squeeze else betp


def decide(m: torch.Tensor, N: int | None = None) -> torch.Tensor:
    """Predicted class index per sample: argmax of the pignistic probability."""
    return pignistic(m, N).argmax(dim=-1)
