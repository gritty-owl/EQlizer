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
    label_smoothing: float = 0.03,
) -> torch.Tensor:
    ce_raw = F.cross_entropy(logits, targets, reduction="none", label_smoothing=label_smoothing)
    pt = torch.exp(-ce_raw).clamp(min=1e-6, max=1.0)
    focal = ((1.0 - pt) ** gamma) * ce_raw
    if class_weights is not None:
        w = class_weights[targets]
        return (focal * w).sum() / w.sum().clamp(min=1e-6)
    return focal.mean()


def logit_adjusted_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    log_priors: torch.Tensor | None = None,
    class_weights: torch.Tensor | None = None,
    tau: float = 0.65,
    gamma: float = 1.5,
    label_smoothing: float = 0.03,
) -> torch.Tensor:
    """Mixup-compatible logit-adjusted focal cross-entropy for imbalanced 5-state learning."""
    n_classes = logits.shape[-1]
    if targets.ndim == 1:
        y_soft = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
    else:
        y_soft = targets.float()
    if label_smoothing > 0.0:
        y_soft = y_soft * (1.0 - label_smoothing) + (label_smoothing / float(n_classes))

    logits_adj = logits + tau * log_priors.unsqueeze(0) if log_priors is not None else logits
    log_p = F.log_softmax(logits_adj, dim=-1)
    p = torch.exp(log_p).clamp(min=1e-6, max=1.0)
    focal_per_cls = ((1.0 - p) ** gamma) * (-y_soft * log_p)

    if class_weights is not None:
        w_mat = class_weights.unsqueeze(0)
        weighted = (focal_per_cls * w_mat).sum(dim=-1)
        w_norm = (y_soft * w_mat).sum(dim=-1).sum().clamp(min=1e-6)
        return weighted.sum() / w_norm
    return focal_per_cls.sum(dim=-1).mean()


def distress_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 2.0,
    hard_neg_weight: float = 1.5,
) -> torch.Tensor:
    """Auxiliary binary distressed-vs-rest loss emphasizing angry/stressed hard negatives."""
    logit_d = logits[:, 4] - torch.logsumexp(logits[:, :4], dim=-1)
    if targets.ndim == 2:
        y_d = targets[:, 4].float()
        hard_neg = (targets[:, 1] + targets[:, 2]).clamp(max=1.0)
    else:
        y_d = (targets == 4).float()
        hard_neg = ((targets == 1) | (targets == 2)).float()
    bce = F.binary_cross_entropy_with_logits(logit_d, y_d, reduction="none")
    w = 1.0 + (pos_weight - 1.0) * y_d + (hard_neg_weight - 1.0) * hard_neg * (1.0 - y_d)
    return (bce * w).sum() / w.sum().clamp(min=1e-6)


class _PreNormResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class Tier0EGemapsMLP(nn.Module):
    """Tier-0 fast CPU model: 93-d Prior-Clamped Dual-Stream eGeMAPS -> A/V + 5 states."""

    def __init__(self, in_dim: int = 93, bottleneck_dim: int = 128, n_classes: int = 5) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            _PreNormResBlock(256, dropout=0.25),
            nn.LayerNorm(256),
            nn.Linear(256, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )
        self.av_head = nn.Linear(bottleneck_dim, 2)
        self.cls_head = nn.Linear(bottleneck_dim, n_classes)
        self.register_buffer("temperature", torch.ones(n_classes, dtype=torch.float32))
        self.register_buffer("logit_bias", torch.zeros(n_classes, dtype=torch.float32))

    def forward_with_bottleneck(self, egemaps_93: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(egemaps_93)
        av = torch.tanh(self.av_head(z))
        logits = self.cls_head(z)
        return av, logits, z

    def forward(self, egemaps_93: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        av, logits, _ = self.forward_with_bottleneck(egemaps_93)
        cal_logits = logits / self.temperature.clamp(min=0.1) + self.logit_bias
        probs = torch.softmax(cal_logits, dim=-1)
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


def fit_class_calibrated_scaling(
    val_logits: torch.Tensor,
    val_targets: torch.Tensor,
    l2_reg: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimize class-balanced L2-regularized NLL on val for per-class T in [0.4, 3.0] + logit_bias."""
    logits = val_logits.detach().float().cpu()
    targets = val_targets.detach().long().cpu()
    n_classes = logits.shape[-1]
    counts = torch.bincount(targets, minlength=n_classes).float().clamp(min=1.0)
    cls_w = counts.sum() / (n_classes * counts)
    sample_w = cls_w[targets]
    sample_w = sample_w / sample_w.sum().clamp(min=1e-6)

    u_init = math.log((1.0 - 0.4) / (3.0 - 1.0))
    u_t = nn.Parameter(torch.full((n_classes,), u_init, dtype=torch.float32))
    bias = nn.Parameter(torch.zeros(n_classes, dtype=torch.float32))
    opt = torch.optim.LBFGS([u_t, bias], lr=0.2, max_iter=100)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        t = 0.4 + 2.6 * torch.sigmoid(u_t)
        scaled = logits / t.unsqueeze(0) + bias.unsqueeze(0)
        ce = F.cross_entropy(scaled, targets, reduction="none")
        nll = (ce * sample_w).sum()
        reg = l2_reg * ((t - 1.0).pow(2).mean() + bias.pow(2).mean())
        loss = nll + reg
        loss.backward()
        return loss

    opt.step(_closure)
    with torch.no_grad():
        t_final = (0.4 + 2.6 * torch.sigmoid(u_t)).clamp(min=0.4, max=3.0)
        b_final = bias - bias.mean()
    return t_final.detach(), b_final.detach()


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


class _SEBlock2d(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention for 2D spectrograms."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3))
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        return x * w


class _DSConvBlock(nn.Module):
    """Lightweight Depthwise-Separable 2D Conv block with GroupNorm + SE (<2 ms CPU)."""

    def __init__(self, in_c: int, out_c: int, stride: tuple[int, int] = (2, 2)) -> None:
        super().__init__()
        g_in = 8 if in_c >= 64 and in_c % 8 == 0 else 4
        g_out = 8 if out_c >= 64 and out_c % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, bias=False),
            nn.GroupNorm(g_in, in_c),
            nn.GELU(),
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
            nn.GroupNorm(g_out, out_c),
            nn.GELU(),
            _SEBlock2d(out_c, reduction=4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DualBranchAcousticNet(nn.Module):
    """Native 8 kHz Dual-Branch Acoustic Model (Branch A: 93-d eGeMAPS + Branch B: Log-Mel + Delta DS-CNN).

    Zero lexical pretraining, zero 8->16 kHz upsampling gap, < 10 ms ONNX FP32 CPU inference.
    """

    def __init__(self, egemaps_dim: int = 93, bottleneck_dim: int = 160, n_classes: int = 5) -> None:
        super().__init__()
        # Branch B: native 8 kHz [Log-Mel, d_mel] [B, 2, 64, 251] -> [B, 128, 4, 16]
        self.spec_cnn = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            _DSConvBlock(32, 64, stride=(2, 2)),
            _DSConvBlock(64, 96, stride=(2, 2)),
            _DSConvBlock(96, 128, stride=(2, 2)),
        )
        # Preserve 4 frequency bands via 1x1 Conv1d before temporal attentive stats pooling
        self.band_proj = nn.Sequential(
            nn.Conv1d(128 * 4, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.spec_attn = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.spec_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        # Branch A: 2-layer residual MLP (93 -> 192 -> 160)
        self.eg_fc1 = nn.Sequential(
            nn.LayerNorm(egemaps_dim),
            nn.Linear(egemaps_dim, 192),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.eg_fc2 = nn.Sequential(
            nn.LayerNorm(192),
            nn.Linear(192, bottleneck_dim),
            nn.Dropout(0.20),
        )
        self.eg_skip = nn.Linear(egemaps_dim, bottleneck_dim)
        self.eg_out = nn.Sequential(
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )
        # Gated residual fusion: z_a + gate * proj(cat[z_a, z_b])
        cat_dim = bottleneck_dim * 2
        self.fuse_gate = nn.Sequential(
            nn.Linear(cat_dim, bottleneck_dim),
            nn.Sigmoid(),
        )
        self.fuse_proj = nn.Sequential(
            nn.Linear(cat_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.av_head = nn.Linear(bottleneck_dim, 2)
        self.cls_head = nn.Linear(bottleneck_dim, n_classes)
        self.register_buffer("temperature", torch.ones(n_classes, dtype=torch.float32))
        self.register_buffer("logit_bias", torch.zeros(n_classes, dtype=torch.float32))

    def forward_with_bottleneck(
        self,
        egemaps_93: torch.Tensor,
        logmel_8k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Temporal delta channel concatenated with static log-mel -> [B, 2, 64, 251]
        d_mel = torch.cat(
            [logmel_8k[:, :, :, :1] * 0.0, logmel_8k[:, :, :, 1:] - logmel_8k[:, :, :, :-1]],
            dim=3,
        )
        mel_2ch = torch.cat([logmel_8k, d_mel], dim=1)
        f = self.spec_cnn(mel_2ch)                    # [B, 128, 4, T']
        f_band = self.band_proj(f.flatten(1, 2))      # [B, 128, T']
        f_t = f_band.transpose(1, 2)                  # [B, T', 128]
        w = torch.softmax(self.spec_attn(f_t), dim=1)
        mean = (w * f_t).sum(dim=1)
        std = torch.sqrt(torch.clamp((w * (f_t - mean.unsqueeze(1)) ** 2).sum(dim=1), min=1e-6))
        z_b = self.spec_proj(torch.cat([mean, std], dim=-1))

        h_eg = self.eg_fc1(egemaps_93)
        z_a = self.eg_out(self.eg_fc2(h_eg) + self.eg_skip(egemaps_93))

        cat_ab = torch.cat([z_a, z_b], dim=-1)
        z = z_a + self.fuse_gate(cat_ab) * self.fuse_proj(cat_ab)
        av = torch.tanh(self.av_head(z))
        logits = self.cls_head(z)
        return av, logits, z

    def forward(self, egemaps_93: torch.Tensor, logmel_8k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        av, logits, _ = self.forward_with_bottleneck(egemaps_93, logmel_8k)
        cal_logits = logits / self.temperature.clamp(min=0.1) + self.logit_bias
        probs = torch.softmax(cal_logits, dim=-1)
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


class ModelEMA:
    """Exponential Moving Average tracker for float model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v.detach())


def cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int = 5,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay LR schedule."""

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return 0.1 + 0.9 * float(ep + 1) / float(max(warmup_epochs, 1))
        progress = float(ep - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def spec_augment(
    mel: torch.Tensor,
    n_freq_masks: int = 2,
    max_f: int = 8,
    n_time_masks: int = 2,
    max_t: int = 25,
) -> torch.Tensor:
    """Vectorized training-only SpecAugment on [B, 1, 64, 251] filled with per-sample mean."""
    out = mel.clone()
    B, _, F_dim, T_dim = out.shape
    dev = out.device
    sample_means = out.mean(dim=(1, 2, 3), keepdim=True)  # [B, 1, 1, 1]
    f_idx = torch.arange(F_dim, device=dev).view(1, 1, F_dim, 1)
    t_idx = torch.arange(T_dim, device=dev).view(1, 1, 1, T_dim)

    mask = torch.zeros((B, 1, F_dim, T_dim), dtype=torch.bool, device=dev)
    for _ in range(n_freq_masks):
        f_w = torch.randint(0, max_f + 1, (B, 1, 1, 1), device=dev)
        f0 = (torch.rand((B, 1, 1, 1), device=dev) * (F_dim - f_w + 1).clamp(min=1)).long()
        mask = mask | ((f_idx >= f0) & (f_idx < f0 + f_w))
    for _ in range(n_time_masks):
        t_w = torch.randint(0, max_t + 1, (B, 1, 1, 1), device=dev)
        t0 = (torch.rand((B, 1, 1, 1), device=dev) * (T_dim - t_w + 1).clamp(min=1)).long()
        mask = mask | ((t_idx >= t0) & (t_idx < t0 + t_w))
    return torch.where(mask, sample_means.expand_as(out), out)


def augment_egemaps_93(
    x_93: torch.Tensor,
    noise_std: float = 0.05,
    drop_prob: float = 0.05,
) -> torch.Tensor:
    """Training-only Gaussian noise + feature dropout on 93-d normalized eGeMAPS."""
    out = x_93
    if noise_std > 0.0:
        out = out + noise_std * torch.randn_like(out)
    if drop_prob > 0.0:
        keep = (torch.rand_like(out) >= drop_prob).float()
        out = out * keep
    return out


def macro_and_distress_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 5) -> tuple[float, float]:
    """Compute macro-F1 across present classes and class-4 (distressed) F1."""
    f1s = []
    distress_f1 = 0.0
    for c in range(n_classes):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0.0 else 0.0
        if np.any(y_true == c):
            f1s.append(f1)
        if c == 4:
            distress_f1 = f1
    return (float(np.mean(f1s)) if f1s else 0.0), distress_f1


def balanced_val_score(v_uar: float, v_macro_f1: float, v_ccc: float, v_distress_f1: float) -> float:
    return 0.4 * v_uar + 0.4 * v_macro_f1 + 0.25 * v_ccc + 0.25 * v_distress_f1


def compute_masked_adv_loss(
    sent_logits: torch.Tensor,
    y_sent: torch.Tensor,
    m_sent: torch.Tensor,
    perm_mix: torch.Tensor | None = None,
    lam_mix: float = 1.0,
) -> torch.Tensor:
    """Per-corpus masked sentence adversary loss (supports unmixed and Mixup batches)."""
    if perm_mix is None:
        ce_s = F.cross_entropy(sent_logits, y_sent, reduction="none")
        return (ce_s * m_sent).sum() / m_sent.sum().clamp(min=1.0)
    ce_a = F.cross_entropy(sent_logits, y_sent, reduction="none") * m_sent
    ce_b = F.cross_entropy(sent_logits, y_sent[perm_mix], reduction="none") * m_sent[perm_mix]
    denom = (lam_mix * m_sent + (1.0 - lam_mix) * m_sent[perm_mix]).sum().clamp(min=1.0)
    return (lam_mix * ce_a + (1.0 - lam_mix) * ce_b).sum() / denom
