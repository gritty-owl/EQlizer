"""Tier-0 (eGeMAPS MLP) & Tier-1 (eGeMAPS + WavLM L2-L6) Trainer with Masked Fixed-Sentence GRL.

Key design guarantees (EQlizer v3.1):
- Stateless window-level head (no cross-call GRU state drift on spliced calls).
- Exact GRL loss sign: L = L_CCC(A,V) + alpha*L_focal(5-state) + beta * m_sent * L_CE(sent_id)
  where GradientReversalFn multiplies gradients by -lambda(epoch) on the backward pass.
- Per-corpus masked sentence head (no disjoint-corpus microphone/accent cheating).
- Exports pure FP32 ONNX head compatible with runtime/model_onnx.py (<1e-4 parity).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class _GradReverseFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lam * grad_output, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradReverseFn.apply(x, lam)


def ganin_lambda(progress: float, max_lam: float = 0.5) -> float:
    p = max(0.0, min(1.0, progress))
    return float(max_lam * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0))


def ccc_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - Concordance Correlation Coefficient averaged across Arousal & Valence."""
    losses = []
    for dim in range(pred.shape[-1]):
        p = pred[:, dim]
        t = target[:, dim]
        mu_p, mu_t = p.mean(), t.mean()
        var_p = ((p - mu_p) ** 2).mean()
        var_t = ((t - mu_t) ** 2).mean()
        cov = ((p - mu_p) * (t - mu_t)).mean()
        ccc = (2.0 * cov) / (var_p + var_t + (mu_p - mu_t) ** 2 + 1e-6)
        losses.append(1.0 - ccc)
    return torch.stack(losses).mean()


def focal_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    gamma: float = 1.5,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, weight=class_weights, reduction="none")
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** gamma) * ce).mean()


class Tier0EGemapsMLP(nn.Module):
    """Tier-0 fast CPU model: 93-d Prior-Clamped Dual-Stream eGeMAPS -> A/V + 5 states."""

    def __init__(self, in_dim: int = 93, bottleneck_dim: int = 128, n_classes: int = 5) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )
        self.av_head = nn.Linear(bottleneck_dim, 2)
        self.cls_head = nn.Linear(bottleneck_dim, n_classes)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward_with_bottleneck(self, egemaps_93: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(egemaps_93)
        av = torch.tanh(self.av_head(z))
        logits = self.cls_head(z)
        return av, logits, z

    def forward(self, egemaps_93: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        av, logits, _ = self.forward_with_bottleneck(egemaps_93)
        probs = torch.softmax(logits / self.temperature.clamp(min=0.1), dim=-1)
        return av, probs


class Tier1FusionHead(nn.Module):
    """Tier-1 Fusion Head: 93-d eGeMAPS + WavLM L2..L6 [B, 5, T, 768] -> A/V + 5 states."""

    def __init__(
        self,
        egemaps_dim: int = 93,
        ssl_dim: int = 768,
        n_ssl_layers: int = 5,
        bottleneck_dim: int = 192,
        n_classes: int = 5,
    ) -> None:
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(n_ssl_layers))
        self.attn_pool = nn.Sequential(
            nn.Linear(ssl_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.ssl_proj = nn.Sequential(
            nn.LayerNorm(ssl_dim * 2),
            nn.Linear(ssl_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.eg_norm = nn.LayerNorm(egemaps_dim)
        self.fusion = nn.Sequential(
            nn.Linear(256 + egemaps_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.av_head = nn.Linear(bottleneck_dim, 2)
        self.cls_head = nn.Linear(bottleneck_dim, n_classes)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward_with_bottleneck(
        self,
        egemaps_93: torch.Tensor,
        ssl_l2_l6: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Softmax layer-weighted sum across L2..L6: [B, 5, T, 768] -> [B, T, 768]
        lw = torch.softmax(self.layer_weights, dim=0).view(1, -1, 1, 1)
        h = (lw * ssl_l2_l6).sum(dim=1)
        # Attentive statistics pooling (mean + std)
        aw = torch.softmax(self.attn_pool(h), dim=1)
        mean = (aw * h).sum(dim=1)
        var = (aw * (h - mean.unsqueeze(1)) ** 2).sum(dim=1)
        std = torch.sqrt(torch.clamp(var, min=1e-6))
        ssl_feat = self.ssl_proj(torch.cat([mean, std], dim=-1))
        z = self.fusion(torch.cat([ssl_feat, self.eg_norm(egemaps_93)], dim=-1))
        av = torch.tanh(self.av_head(z))
        logits = self.cls_head(z)
        return av, logits, z

    def forward(self, egemaps_93: torch.Tensor, ssl_l2_l6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        av, logits, _ = self.forward_with_bottleneck(egemaps_93, ssl_l2_l6)
        probs = torch.softmax(logits / self.temperature.clamp(min=0.1), dim=-1)
        return av, probs


class MaskedSentenceAdversary(nn.Module):
    """Train-time-only GRL sentence classifier (dropped before ONNX export)."""

    def __init__(self, bottleneck_dim: int, n_sentences: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(bottleneck_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_sentences),
        )

    def forward(self, z: torch.Tensor, lam: float) -> torch.Tensor:
        return self.net(grad_reverse(z, lam))


def fit_temperature_scaling(val_logits: torch.Tensor, val_targets: torch.Tensor) -> float:
    """Optimize scalar temperature T > 0 on validation speakers via NLL minimization."""
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def _closure():
        opt.zero_grad()
        t = torch.exp(log_t).clamp(min=0.2, max=5.0)
        loss = F.cross_entropy(val_logits / t, val_targets)
        loss.backward()
        return loss

    opt.step(_closure)
    return float(torch.exp(log_t).clamp(min=0.2, max=5.0).item())


def export_tier0_onnx(model: Tier0EGemapsMLP, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    m_cpu = model.eval().cpu()
    dummy = torch.randn(1, 93, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            m_cpu,
            (dummy,),
            str(out),
            input_names=["egemaps_93"],
            output_names=["av", "probs"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    return out


def export_tier1_head_onnx(model: Tier1FusionHead, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    m_cpu = model.eval().cpu()
    dummy_eg = torch.randn(1, 93, dtype=torch.float32)
    dummy_ssl = torch.randn(1, 5, 124, 768, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            m_cpu,
            (dummy_eg, dummy_ssl),
            str(out),
            input_names=["egemaps_93", "ssl_l2_l6"],
            output_names=["av", "probs"],
            dynamic_axes={"ssl_l2_l6": {2: "frames"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    return out


class _DSConvBlock(nn.Module):
    """Lightweight Depthwise-Separable 2D Conv block (<2 ms CPU)."""

    def __init__(self, in_c: int, out_c: int, stride: tuple[int, int] = (2, 2)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.GELU(),
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DualBranchAcousticNet(nn.Module):
    """Native 8 kHz Dual-Branch Acoustic Model (Branch A: 93-d eGeMAPS + Branch B: Log-Mel DS-CNN).

    Zero lexical pretraining, zero 8->16 kHz upsampling gap, < 10 ms ONNX FP32 CPU inference.
    """

    def __init__(self, egemaps_dim: int = 93, bottleneck_dim: int = 160, n_classes: int = 5) -> None:
        super().__init__()
        # Branch B: native 8 kHz Log-Mel [B, 1, 64, 251] -> [B, 128, 4, 16] -> attentive stats pool
        self.spec_cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            _DSConvBlock(32, 64, stride=(2, 2)),
            _DSConvBlock(64, 96, stride=(2, 2)),
            _DSConvBlock(96, 128, stride=(2, 2)),
        )
        self.spec_attn = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.spec_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        # Branch A: 93-d Prior-Clamped Dual-Stream eGeMAPS
        self.eg_branch = nn.Sequential(
            nn.LayerNorm(egemaps_dim),
            nn.Linear(egemaps_dim, 128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        # Fusion bottleneck
        self.fusion = nn.Sequential(
            nn.Linear(256, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.av_head = nn.Linear(bottleneck_dim, 2)
        self.cls_head = nn.Linear(bottleneck_dim, n_classes)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward_with_bottleneck(
        self,
        egemaps_93: torch.Tensor,
        logmel_8k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Spec CNN -> frequency mean -> time-axis attentive stats pooling
        f = self.spec_cnn(logmel_8k)             # [B, 128, F', T']
        f_t = f.mean(dim=2).transpose(1, 2)      # [B, T', 128]
        w = torch.softmax(self.spec_attn(f_t), dim=1)
        mean = (w * f_t).sum(dim=1)
        std = torch.sqrt(torch.clamp((w * (f_t - mean.unsqueeze(1)) ** 2).sum(dim=1), min=1e-6))
        z_b = self.spec_proj(torch.cat([mean, std], dim=-1))
        z_a = self.eg_branch(egemaps_93)
        z = self.fusion(torch.cat([z_a, z_b], dim=-1))
        av = torch.tanh(self.av_head(z))
        logits = self.cls_head(z)
        return av, logits, z

    def forward(self, egemaps_93: torch.Tensor, logmel_8k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        av, logits, _ = self.forward_with_bottleneck(egemaps_93, logmel_8k)
        probs = torch.softmax(logits / self.temperature.clamp(min=0.1), dim=-1)
        return av, probs


def export_dual_branch_onnx(model: DualBranchAcousticNet, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    m_cpu = model.eval().cpu()
    dummy_eg = torch.randn(1, 93, dtype=torch.float32)
    dummy_mel = torch.randn(1, 1, 64, 251, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            m_cpu,
            (dummy_eg, dummy_mel),
            str(out),
            input_names=["egemaps_93", "logmel_8k"],
            output_names=["av", "probs"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    return out
