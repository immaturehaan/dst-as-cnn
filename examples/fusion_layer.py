"""
Use the operator as a fusion layer inside your own model.

Two branches (two views, two modalities, two backbones -- whatever the sources
are in your setting) each produce class scores.  The layer turns each into a
mass function, fuses them with the operator, and returns a probability vector
over the classes, so it plugs straight into a cross-entropy loss.

    python examples/fusion_layer.py
"""

import torch
import torch.nn as nn

from dst_conv import DSTConv1d, dempster_normalize, pignistic, probs_to_bpa

N_CLASSES = 5


class TwoBranchModel(nn.Module):
    """Any two encoders, fused by Dempster's rule instead of by concatenation."""

    def __init__(self, d1: int, d2: int, n_classes: int, alpha: float = 0.9):
        super().__init__()
        self.head1 = nn.Linear(d1, n_classes)
        self.head2 = nn.Linear(d2, n_classes)
        self.n_classes, self.alpha = n_classes, alpha
        # The operator holds no trainable weights: it is the exact rule.
        self.fusion = DSTConv1d(n_classes)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        p1 = torch.softmax(self.head1(x1), dim=-1)
        p2 = torch.softmax(self.head2(x2), dim=-1)

        # class probabilities -> mass functions (singletons + Omega)
        m = torch.stack(
            [probs_to_bpa(p1, self.alpha), probs_to_bpa(p2, self.alpha)], dim=1
        )
        # fuse, then read the decision off the full pignistic transform
        m_out = dempster_normalize(self.fusion(m))
        return pignistic(m_out, self.n_classes)


torch.manual_seed(0)
model = TwoBranchModel(d1=16, d2=8, n_classes=N_CLASSES)
x1, x2 = torch.randn(32, 16), torch.randn(32, 8)
y = torch.randint(0, N_CLASSES, (32,))

betp = model(x1, x2)
print(f"output shape      : {tuple(betp.shape)}")
print(f"rows sum to       : {betp.sum(-1).mean():.6f}")

# gradients flow through the fusion back into both encoders
loss = nn.functional.nll_loss(betp.clamp_min(1e-12).log(), y)
loss.backward()
print(f"loss              : {loss.item():.4f}")
print(f"grad on head1     : {model.head1.weight.grad.abs().mean():.3e}")
print(f"grad on head2     : {model.head2.weight.grad.abs().mean():.3e}")
print(
    "\nNote: the frame of discernment is the class set, so the mass vectors have\n"
    f"length 2^{N_CLASSES} = {2 ** N_CLASSES}.  Memory grows as 2^N per sample per source,\n"
    "which is practical up to roughly N = 20 classes."
)
