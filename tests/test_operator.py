"""The operator is exact: it matches the definitions and it conserves mass."""

import numpy as np
import pytest
import torch

from dst_conv import (
    DSTConv1d,
    DSTConv2d,
    combine_sequential,
    dempster_normalize,
    random_bpa,
    rules,
    validate_bpa,
)

from . import reference


def _pair(N, batch=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    m1 = random_bpa(N, batch, generator=g, dtype=torch.float64)
    m2 = random_bpa(N, batch, generator=g, dtype=torch.float64)
    return torch.stack([m1, m2], dim=1)


@pytest.mark.parametrize("N", [1, 2, 3, 5, 8])
def test_conjunctive_matches_definition(N):
    m = _pair(N)
    got = DSTConv1d(N).double()(m).numpy()
    for b in range(m.shape[0]):
        want = reference.conjunctive(m[b, 0].numpy(), m[b, 1].numpy())
        assert np.abs(got[b] - want).max() < 1e-12


@pytest.mark.parametrize("N", [2, 4, 6])
def test_dempster_is_a_valid_bpa(N):
    m = _pair(N)
    out = dempster_normalize(DSTConv1d(N).double()(m))
    assert validate_bpa(out, atol=1e-10)


@pytest.mark.parametrize("N", [1, 2, 3, 5])
def test_conv2d_agrees_with_conv1d(N):
    m = _pair(N)
    a = DSTConv1d(N).double()(m)
    b = DSTConv2d(N).double()(m)
    assert torch.allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("K", [2, 3, 5])
def test_allone_equals_sequential(K):
    """One pass over K sources folds them all."""
    N = 4
    g = torch.Generator().manual_seed(7)
    m = torch.stack([random_bpa(N, 3, generator=g, dtype=torch.float64) for _ in range(K)], dim=1)
    op = DSTConv1d(N).double()
    assert torch.allclose(op(m), combine_sequential(op, m), atol=1e-12)


def test_order_does_not_matter():
    """The conjunctive rule is commutative and associative."""
    N = 4
    g = torch.Generator().manual_seed(11)
    m = torch.stack([random_bpa(N, 2, generator=g, dtype=torch.float64) for _ in range(3)], dim=1)
    op = DSTConv1d(N).double()
    assert torch.allclose(op(m), op(m.flip(dims=[1])), atol=1e-12)


def test_vacuous_mass_is_neutral():
    """Combining with the vacuous BPA (all mass on Omega) changes nothing."""
    N = 5
    g = torch.Generator().manual_seed(13)
    m1 = random_bpa(N, 2, generator=g, dtype=torch.float64)
    vac = torch.zeros_like(m1)
    vac[:, -1] = 1.0
    out = DSTConv1d(N).double()(torch.stack([m1, vac], dim=1))
    assert torch.allclose(out, m1, atol=1e-12)


def test_sparse_input_is_supported():
    N, F = 10, 8
    g = torch.Generator().manual_seed(17)
    m = torch.stack(
        [random_bpa(N, 2, n_focal=F, generator=g, dtype=torch.float64) for _ in range(2)], dim=1
    )
    out = dempster_normalize(DSTConv1d(N).double()(m))
    assert validate_bpa(out, atol=1e-10)


def test_shape_errors_are_reported():
    op = DSTConv1d(3)
    with pytest.raises(ValueError):
        op(torch.rand(2, 2, 7))          # wrong length
    with pytest.raises(ValueError):
        op(torch.rand(2, 1, 8))          # a single source


@pytest.mark.parametrize("N, K", [(4, 32), (4, 64), (10, 32), (10, 64)])
@pytest.mark.parametrize("combine", [lambda op, m: dempster_normalize(op(m)), rules.dempster])
def test_many_sources_in_single_precision(N, K, combine):
    """kappa rounds to 1 here, yet one pass still matches normalising at every step."""
    g = torch.Generator().manual_seed(0)
    m = torch.stack([random_bpa(N, 4, generator=g) for _ in range(K)], dim=1)
    op = DSTConv1d(N)
    want = m[:, 0].double()
    for k in range(1, K):
        want = dempster_normalize(op(torch.stack([want, m[:, k].double()], dim=1)))
    got = combine(op, m)
    assert validate_bpa(got)
    assert torch.allclose(got.double(), want, atol=1e-6)


@pytest.mark.parametrize("combine", [lambda op, m: dempster_normalize(op(m)), rules.dempster])
def test_total_conflict_is_reported(combine):
    m = torch.zeros(1, 2, 8)
    m[0, 0, 1] = m[0, 1, 2] = 1.0           # {A} against {B}
    with pytest.raises(RuntimeError, match="total conflict"):
        combine(DSTConv1d(3), m)
