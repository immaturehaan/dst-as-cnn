"""
Fuse many sources in one pass.

    python examples/multi_source.py
"""

import torch

from dst_conv import DSTConv1d, combine_sequential, dempster_normalize, random_bpa

N, K, B = 6, 8, 4

g = torch.Generator().manual_seed(0)
m = torch.stack([random_bpa(N, B, generator=g) for _ in range(K)], dim=1)  # (B, K, 2^N)

op = DSTConv1d(N).eval()
with torch.no_grad():
    allone = op(m)                       # one pass over all K sources
    seq = combine_sequential(op, m)      # fold one source at a time

print(f"N = {N}, sources K = {K}, batch = {B}")
print(f"max |allone - sequential| = {(allone - seq).abs().max():.3e}")

m_out = dempster_normalize(allone)
print(f"combined mass sums to    = {m_out.sum(-1).mean():.6f}")

# The same call works on the GPU; nothing else changes.
if torch.cuda.is_available():
    with torch.no_grad():
        out_gpu = op.cuda()(m.cuda())
    print(f"max |cpu - gpu|          = {(allone - out_gpu.cpu()).abs().max():.3e}")
