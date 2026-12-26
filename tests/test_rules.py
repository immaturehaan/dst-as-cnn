"""The rule-specific kernels reproduce the classic rules."""

import numpy as np
import pytest
import torch

from dst_conv import DSTConv1d, random_bpa, rules, validate_bpa

from . import reference


def _pair(N, batch=4, seed=3):
    g = torch.Generator().manual_seed(seed)
    m1 = random_bpa(N, batch, generator=g, dtype=torch.float64)
    m2 = random_bpa(N, batch, generator=g, dtype=torch.float64)
    return torch.stack([m1, m2], dim=1)


def _normalised(v):
    v = v.copy()
    v[0] = 0.0
    return v / v.sum()


@pytest.mark.parametrize(
    "name, ref",
    [
        ("dempster", reference.dempster),
        ("yager", reference.yager),
        ("disjunctive", reference.disjunctive),
        ("dubois_prade", reference.dubois_prade),
    ],
)
@pytest.mark.parametrize("N", [2, 3, 5])
def test_rule_matches_definition(name, ref, N):
    m = _pair(N)
    op = DSTConv1d(N).double()
    got = rules.RULES[name](op, m).numpy()
    for b in range(m.shape[0]):
        want = _normalised(ref(m[b, 0].numpy(), m[b, 1].numpy()))
        assert np.abs(got[b] - want).max() < 1e-12, name


@pytest.mark.parametrize("name", ["dempster", "yager", "disjunctive", "dubois_prade"])
def test_rule_output_is_a_valid_bpa(name):
    m = _pair(4)
    out = rules.RULES[name](DSTConv1d(4).double(), m)
    assert validate_bpa(out, atol=1e-10)


def test_table_a7_example():
    """A worked example on Omega = {A, B, C} with two sources."""
    # bitmask order: {}, {A}, {B}, {A,B}, {C}, {A,C}, {B,C}, Omega
    m1 = torch.tensor([[0.0, 0.50, 0.10, 0.05, 0.05, 0.05, 0.05, 0.20]], dtype=torch.float64)
    m2 = torch.tensor([[0.0, 0.10, 0.50, 0.10, 0.05, 0.05, 0.05, 0.15]], dtype=torch.float64)
    m = torch.stack([m1, m2], dim=1)
    op = DSTConv1d(3).double()

    expected = {
        "dempster":     [0.3878, 0.3878, 0.0531, 0.0571, 0.0327, 0.0327, 0.0490],
        "yager":        [0.2375, 0.2375, 0.0325, 0.0350, 0.0200, 0.0200, 0.4175],
        "dubois_prade": [0.2375, 0.2375, 0.2925, 0.0350, 0.0500, 0.0500, 0.0975],
        "disjunctive":  [0.0500, 0.0500, 0.3550, 0.0025, 0.0675, 0.0675, 0.4075],
    }
    # the table lists subsets as {A}, {B}, {A,B}, {C}, {A,C}, {B,C}, Omega
    order = [1, 2, 3, 4, 5, 6, 7]
    for name, want in expected.items():
        got = rules.RULES[name](op, m)[0, order].numpy()
        assert np.abs(got - np.array(want)).max() < 5e-5, name
