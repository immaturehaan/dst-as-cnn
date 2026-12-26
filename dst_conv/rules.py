"""
rules.py -- the other combination rules, through the same operator.

Every rule here runs on :class:`~dst_conv.conv1d.DSTConv1d`; what changes is the
kernels, or a rearrangement of the operator's input and output:

  ================  ====================================================
  rule              how it is obtained
  ================  ====================================================
  ``smets``         the operator as is -- the unnormalised conjunctive
                    rule, with the conflict kept at index 0
  ``dempster``      Smets, then divide by 1 - kappa
  ``yager``         Smets, then move the conflict to Omega
  ``disjunctive``   Smets on the bit-complement ordering: reverse the
                    inputs, combine, reverse the output
  ``dubois_prade``  conjunctive part + disjoint-union part, the latter
                    through h^N with its own kernel pair
  ================  ====================================================

All of them take the operator and a (B, K, 2^N) stack of mass functions and
return a normalised mass function of shape (B, 2^N).
"""

from __future__ import annotations

import torch

from .conv1d import dempster_normalize
from .conv2d import h2d

__all__ = ["smets", "dempster", "yager", "disjunctive", "dubois_prade", "RULES"]

# Kernel pair of the disjoint-union component of the Dubois-Prade rule.
_DP_K0 = ((1.0, 0.0), (0.0, 0.0))
_DP_K1 = ((0.0, 1.0), (1.0, 0.0))


def smets(op, m: torch.Tensor) -> torch.Tensor:
    """Unnormalised conjunctive rule: the operator's own output, conflict kept."""
    return op(m)


def dempster(op, m: torch.Tensor) -> torch.Tensor:
    """Dempster's rule: conjunctive, then normalise away the conflict."""
    return dempster_normalize(op(m))


def yager(op, m: torch.Tensor) -> torch.Tensor:
    """Yager's rule: conjunctive, then the conflict goes to Omega instead."""
    mc = op(m)
    out = mc.clone()
    out[:, -1] = out[:, -1] + out[:, 0]
    out[:, 0] = 0.0
    return dempster_normalize(out)


def disjunctive(op, m: torch.Tensor) -> torch.Tensor:
    """Disjunctive rule: the conjunctive operator on the bit-complement ordering.

    Reversing a mass vector maps every subset to its complement, so the
    conjunctive rule run on reversed inputs is the disjunctive rule; the output
    is reversed back.
    """
    return dempster_normalize(torch.flip(op(torch.flip(m, dims=[-1])), dims=[-1]))


def dubois_prade(op, m: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Dubois-Prade rule: conjunctive part plus disjoint-union part.

    Only defined for two sources.  The second part goes through the 2D network,
    so its cost is O(2^{2N}) -- practical up to about N = 12, and it is chunked
    over the batch.
    """
    if m.shape[1] != 2:
        raise ValueError("the Dubois-Prade rule is defined here for two sources")
    N = m.shape[-1].bit_length() - 1
    C = op(m)
    m1, m2 = m[:, 0], m[:, 1]
    parts = [
        h2d(m1[i:i + chunk], m2[i:i + chunk], N, _DP_K0, _DP_K1)
        for i in range(0, m1.shape[0], chunk)
    ]
    return dempster_normalize(C + torch.cat(parts, dim=0))


RULES = {
    "smets": smets,
    "dempster": dempster,
    "yager": yager,
    "disjunctive": disjunctive,
    "dubois_prade": dubois_prade,
}
