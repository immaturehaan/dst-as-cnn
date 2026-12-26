"""
reference.py -- naive reference implementations, straight from the definitions.

These loop over the whole power set, so they are far too slow to be useful in
practice; their only job is to be obviously correct, so the tests can check the
convolutional operator against the textbook formulas without depending on any
external belief-function library.
"""

from __future__ import annotations

import numpy as np

__all__ = ["conjunctive", "dempster", "yager", "disjunctive", "dubois_prade"]


def conjunctive(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """m(A) = sum_{B and C = A} m1(B) m2(C); entry 0 is the conflict."""
    L = len(m1)
    out = np.zeros(L)
    for i in range(L):
        if m1[i] == 0:
            continue
        for j in range(L):
            out[i & j] += m1[i] * m2[j]
    return out


def dempster(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """Conjunctive, normalised by 1 - kappa."""
    out = conjunctive(m1, m2)
    kappa = out[0]
    out[0] = 0.0
    return out / (1.0 - kappa)


def yager(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """Conjunctive, with the conflict moved to Omega."""
    out = conjunctive(m1, m2)
    out[-1] += out[0]
    out[0] = 0.0
    return out


def disjunctive(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """m(A) = sum_{B or C = A} m1(B) m2(C)."""
    L = len(m1)
    out = np.zeros(L)
    for i in range(L):
        if m1[i] == 0:
            continue
        for j in range(L):
            out[i | j] += m1[i] * m2[j]
    return out


def dubois_prade(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """Intersection where the sources agree, union where they conflict."""
    L = len(m1)
    out = np.zeros(L)
    for i in range(L):
        if m1[i] == 0:
            continue
        for j in range(L):
            out[(i & j) if (i & j) else (i | j)] += m1[i] * m2[j]
    out[0] = 0.0
    return out
