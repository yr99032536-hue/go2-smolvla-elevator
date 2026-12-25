"""Portable PyTorch components from the Go2 elevator SmolVLA experiment.

The surrounding policy supplies image tokens, normalized actions and the flow
predictor. All adapters below can be exercised on CPU without a checkpoint.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Zero-initialized residual on a frozen image attention projection."""

    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.a = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device)
        )
        self.b = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        for p in base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale


class Temporal(nn.Module):
    """Input shapes [B, 4, 2, patches, D], [B, 4, 16] and [B, 4]."""

    def __init__(self, dim):
        super().__init__()
        self.input = nn.Linear(dim * 2 + 16, 256)
        self.position = nn.Parameter(torch.randn(4, 256) * 0.01)
        layer = nn.TransformerEncoderLayer(
            256, 4, 512, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(256)
        self.output = nn.Linear(256, dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, states, valid):
        # Current images retain their full patch sequences; pooling is history-only.
        x = torch.cat([features.mean(3).flatten(2), states], -1)
        x = self.input(x) + self.position[None]
        # Clamped start frames are context padding; permit one anchor to avoid all-masked rows.
        visible = valid.clone()
        visible[:, 0] = True
        mask = torch.triu(
            torch.ones(4, 4, device=x.device, dtype=torch.bool), diagonal=1
        )
        h = self.norm(self.encoder(x, mask=mask, src_key_padding_mask=~visible))
        return h, self.output(h[:, -1])


class Fusion(nn.Module):
    """Fuse matching RGB and pseudo-depth patch sequences during training."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, 256)
        self.attn = nn.MultiheadAttention(256, 4, dropout=0.0, batch_first=True)
        self.out = nn.Linear(256, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, rgb, depth):
        b, h, c, n, d = rgb.shape
        r = self.down(self.norm(rgb.flatten(0, 2)))
        z = self.down(self.norm(depth.flatten(0, 2)))
        combined = torch.cat([r, z], 1)
        attended, _ = self.attn(combined, combined, combined, need_weights=False)
        a, both = attended.chunk(2, dim=1)
        fused = (a + both + r + z) * 0.5
        return rgb + self.out(fused).reshape(b, h, c, n, d)


def adapt_vision(layers):
    """Apply to the vision encoder after freezing the base backbone."""
    if len(layers) < 4:
        raise ValueError("Expected at least four vision blocks")
    for layer in layers[-4:]:
        for name in ("q_proj", "v_proj"):
            projection = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, LoRALinear(projection, rank=8, alpha=16))


def flow_sample(action, noise, tau):
    """Both branches receive the same interpolation and flow time."""
    t = tau[:, None, None]
    return t * noise + (1 - t) * action, noise - action


def objective(student, teacher, target, padding, rgb, fused, hs, ht, valid, update):
    """Return action and feature terms for separate micro-batch weighting.

    Flows are [B, 25, channels]. Only the first 10 channels are physical.
    padding marks unused action steps. valid marks real history observations.
    The depth branch receives its own supervised loss. Distillation targets
    are detached to keep imitation gradients on the RGB side.
    """
    mask = (~padding)[:, :, None]
    if not mask.any():
        raise ValueError("A batch needs at least one valid action")

    def masked_mse(x, y):
        return ((x[:, :, :10] - y[:, :, :10]).square() * mask).sum() / (mask.sum() * 10)

    bc = masked_mse(student, target) + masked_mse(teacher, target)
    action = masked_mse(student, teacher.detach())
    fs = F.layer_norm(rgb.float(), (rgb.shape[-1],))
    ft = F.layer_norm(fused.detach().float(), (fused.shape[-1],))
    spatial = (
        (fs - ft).square().mean((2, 3, 4)) * valid
    ).sum() / valid.sum().clamp_min(1)

    def velocity(h):
        return (h[:, 2:].float() - h[:, :-2].float()) / 0.4

    delta = velocity(hs) - velocity(ht.detach())
    span = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
    temporal = (delta.square().mean(-1) * span).sum() / span.sum().clamp_min(1)
    ramp = max(0.0, min(1.0, (update - 100) / 100))
    return bc + 0.5 * ramp * action, 0.1 * ramp * (spatial + temporal)
