"""
The same operator, other combination rules.

Swapping the kernels, or reordering the operator's input and output, gives
Yager's rule, the disjunctive rule and the Dubois-Prade rule. 

    python examples/other_rules.py
"""

import torch

from dst_conv import DSTConv1d, mask_to_subset, rules

N = 3
names = ["A", "B", "C"]

#                  {}   {A}  {B} {A,B}  {C} {A,C} {B,C} Omega
m1 = torch.tensor([0.0, 0.50, 0.10, 0.05, 0.05, 0.05, 0.05, 0.20], dtype=torch.float64)
m2 = torch.tensor([0.0, 0.10, 0.50, 0.10, 0.05, 0.05, 0.05, 0.15], dtype=torch.float64)
m = torch.stack([m1, m2]).unsqueeze(0)

op = DSTConv1d(N).double().eval()
names_of_rules = ["dempster", "yager", "dubois_prade", "disjunctive"]

with torch.no_grad():
    out = {r: rules.RULES[r](op, m)[0] for r in names_of_rules}

header = f"{'subset':>10}  {'m1':>6}  {'m2':>6}" + "".join(f"{r:>14}" for r in names_of_rules)
print(header)
for k in range(1 << N):
    row = f"{mask_to_subset(k, names):>10}  {m1[k]:6.4f}  {m2[k]:6.4f}"
    row += "".join(f"{out[r][k]:14.4f}" for r in names_of_rules)
    print(row)
print(f"{'sum':>10}  {m1.sum():6.4f}  {m2.sum():6.4f}" + "".join(f"{out[r].sum():14.4f}" for r in names_of_rules))
