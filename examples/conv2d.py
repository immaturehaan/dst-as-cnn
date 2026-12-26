"""
The 2D operator, side by side with the 1D one.

Both compute the same conjunctive combination.  The 2D form works on the
2^N x 2^N joint-mass matrix and costs O(2^{2N}); the 1D form works on vectors
of length 2^N and costs O(N 2^N), which is why it is the one you normally use.
The 2D form takes exactly two sources, while the 1D form fuses any number of
them in a single pass.

    python examples/conv2d.py
"""

import torch

from dst_conv import DSTConv1d, DSTConv2d, dempster_normalize, mask_to_subset

N = 3                                    # Omega = {A, B, C}
names = ["A", "B", "C"]

#            {}   {A}  {B} {A,B}  {C} {A,C} {B,C}  Omega
m1 = torch.tensor([0.0, 0.50, 0.10, 0.05, 0.05, 0.05, 0.05, 0.20])
m2 = torch.tensor([0.0, 0.10, 0.50, 0.10, 0.05, 0.05, 0.05, 0.15])

m = torch.stack([m1, m2]).unsqueeze(0)   # (batch, 2, 2^N)

op1 = DSTConv1d(N).eval()
op2 = DSTConv2d(N).eval()

with torch.no_grad():
    conj_1d = op1(m)
    conj_2d = op2(m)

print(f"{'subset':>10}  {'conv1d':>10}  {'conv2d':>10}")
for k in range(1 << N):
    print(f"{mask_to_subset(k, names):>10}  {conj_1d[0, k]:10.6f}  {conj_2d[0, k]:10.6f}")
print(f"\nmax |conv1d - conv2d| = {(conj_1d - conj_2d).abs().max():.3e}")

out = dempster_normalize(conj_2d)
print(f"after Dempster normalisation the 2D output sums to {out.sum():.6f}")

# What the two operators work on, for the same frame.
print(f"\nN = {N}: the 1D form holds {1 << N} numbers per source,"
      f" the 2D form a {1 << N} x {1 << N} matrix")
print("Doubling the frame squares that matrix, so the 1D form is the practical one.")
print("conv2d takes exactly two sources; conv1d fuses any number in one pass.")
