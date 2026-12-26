# DST as CNN

Framing Dempster-Shafer Evidence Combination as Convolutional Networks.

## Install

```bash
git clone https://github.com/immaturehaan/dst-as-cnn
cd dst-as-cnn
pip install -e .
```

PyTorch and NumPy are the only dependencies.

## Quickstart

```python
import torch
from dst_conv import DSTConv1d, dempster_normalize

N = 3                                     # frame of discernment, |Omega| = N
op = DSTConv1d(N).eval()

m = torch.rand(4, 2, 2 ** N)              # (batch, sources, 2^N)
m[:, :, 0] = 0                            # m(empty set) = 0
m = m / m.sum(-1, keepdim=True)           # each row is a valid BPA

m_out = dempster_normalize(op(m))         # Dempster's rule
```

Mass vectors are in **bitmask order**: index `k` is the subset whose binary
expansion is `k` (bit `i` set means hypothesis `i` is in the subset), so index
`0` is the empty set and index `2^N - 1` is `Omega`. `op(m)` returns the
unnormalised conjunctive combination, whose entry `0` is the conflict `kappa`;
`dempster_normalize` divides it away.

## Combining many sources

`DSTConv1d` takes any number of sources `K >= 2`. Stack the mass functions along
dimension 1 and call the operator once; there is no loop over the sources.

```python
import torch
from dst_conv import DSTConv1d, random_bpa, rules

N, K, batch = 4, 8, 32                    # 4 hypotheses, 8 sources, 32 samples
op = DSTConv1d(N).eval()

sources = [random_bpa(N, batch) for _ in range(K)]   # K tensors, each (batch, 2^N)
m = torch.stack(sources, dim=1)                      # (batch, K, 2^N)

m_out = rules.dempster(op, m)                        # (batch, 2^N), rows sum to 1
```

Replace `random_bpa` with your own mass functions, for example
`probs_to_bpa(p, alpha)` for the class probabilities `p` of each classifier. To
run on a GPU, move both `op` and `m` there with `.to("cuda")`.

See `examples/multi_source.py`. `DSTConv2d` is the 2D form of the operator and takes
exactly two sources; see `examples/conv2d.py`.

The mass that survives the conflict shrinks as sources are added. If it becomes
too small for single precision, `rules.dempster` raises a "total conflict" error;
converting `m` with `m.double()` extends the range.

## As a fusion layer in your model

The common case is two or more branches that each produce class scores. Turn
each into a mass function, fuse, and decide with the pignistic transform. The
result is a probability vector over the classes, so it goes straight into a
cross-entropy loss and gradients flow back into both encoders.

```python
import torch
import torch.nn as nn
from dst_conv import DSTConv1d, dempster_normalize, pignistic, probs_to_bpa

class TwoBranchModel(nn.Module):
    def __init__(self, d1, d2, n_classes, alpha=0.9):
        super().__init__()
        self.head1, self.head2 = nn.Linear(d1, n_classes), nn.Linear(d2, n_classes)
        self.fusion = DSTConv1d(n_classes)        # no trainable weights: exact rule
        self.n_classes, self.alpha = n_classes, alpha

    def forward(self, x1, x2):
        p1 = torch.softmax(self.head1(x1), -1)
        p2 = torch.softmax(self.head2(x2), -1)
        m = torch.stack([probs_to_bpa(p1, self.alpha),
                         probs_to_bpa(p2, self.alpha)], dim=1)
        return pignistic(dempster_normalize(self.fusion(m)), self.n_classes)
```

`probs_to_bpa` gives each singleton the mass `alpha * p_i` and puts the
remaining `1 - alpha` on `Omega`: the reliability `alpha` is how much the source
is trusted. See `examples/fusion_layer.py`.

## Other combination rules

Swapping the kernels, or reordering the operator's input and output, gives the
other classic rules:

```python
from dst_conv import rules
rules.dempster(op, m)      # conjunctive, conflict normalised away
rules.smets(op, m)         # conjunctive, conflict kept at index 0
rules.yager(op, m)         # conflict moved to Omega
rules.disjunctive(op, m)   # union instead of intersection
rules.dubois_prade(op, m[:, :2])  # two sources only: intersection where they agree, union where they conflict
```

`examples/other_rules.py` prints a worked example on three hypotheses, and
`tests/test_rules.py` checks every rule against the textbook definition.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Status

This release covers the fixed operators, `DSTConv1d` and `DSTConv2d`. The
learnable rule reported in the paper is part of ongoing research and will be
released later.

## Citation

```bibtex
@article{LAM2026111572,
  title    = {Framing Dempster–Shafer evidence combination as convolutional networks for efficient mass function computation},
  journal  = {Computers and Electrical Engineering},
  volume   = {140},
  pages    = {111572},
  year     = {2026},
  issn     = {0045-7906},
  doi      = {10.1016/j.compeleceng.2026.111572},
  url      = {https://www.sciencedirect.com/science/article/pii/S0045790626006427},
  author   = {Han Lam and Khoa Pho and Vinh Vo and Toan Nguyen-Mau and Van-Nam Huynh},
  keywords = {Dempster–Shafer Theory, Evidence theory, Convolutional networks, Convolutional operators}
}
```
