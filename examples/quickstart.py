"""
Combine two mass functions with Dempster's rule.

    python examples/quickstart.py
"""

import torch

from dst_conv import DSTConv1d, dempster_normalize, mask_to_subset

N = 3                                    # Omega = {A, B, C}
names = ["A", "B", "C"]

# Mass vectors are in bitmask order: index k is the subset whose binary
# expansion is k.  Index 0 is the empty set, index 2^N - 1 is Omega.
#            {}   {A}  {B} {A,B}  {C} {A,C} {B,C}  Omega
m1 = torch.tensor([0.0, 0.50, 0.10, 0.05, 0.05, 0.05, 0.05, 0.20])
m2 = torch.tensor([0.0, 0.10, 0.50, 0.10, 0.05, 0.05, 0.05, 0.15])

op = DSTConv1d(N).eval()
m = torch.stack([m1, m2]).unsqueeze(0)   # (batch, sources, 2^N)

with torch.no_grad():
    m_conj = op(m)                       # unnormalised: entry 0 is the conflict
    m_out = dempster_normalize(m_conj)

print(f"conflict kappa = {m_conj[0, 0]:.4f}\n")
print(f"{'subset':>10}  {'m1':>6}  {'m2':>6}  {'m1 (+) m2':>10}")
for k in range(1 << N):
    print(
        f"{mask_to_subset(k, names):>10}  {m1[k]:6.4f}  {m2[k]:6.4f}  {m_out[0, k]:10.4f}"
    )
print(f"{'sum':>10}  {m1.sum():6.4f}  {m2.sum():6.4f}  {m_out.sum():10.4f}")
