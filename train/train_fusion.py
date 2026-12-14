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


from runtime.normaliser import build_egemaps_sanitizer_matrix


def logit_adjusted_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    log_priors: torch.Tensor,
    mask: torch.Tensor,
    tau_la: float = 0.85,
    sample_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.03,
) -> torch.Tensor:
    """Menon et al. (ICLR 2021) Logit-Adjusted Cross-Entropy for balanced UAR optimization."""
    m = mask.bool().reshape(-1)
    if not torch.any(m):
        return logits.sum() * 0.0
    l_m = logits[m]
    t_m = targets[m]
    adj_logits = l_m + float(tau_la) * log_priors.to(l_m.device).unsqueeze(0)
    ce = F.cross_entropy(adj_logits, t_m, reduction="none", label_smoothing=label_smoothing)
    if sample_weights is not None:
        w = sample_weights.reshape(-1)[m]
        return (w * ce).sum() / w.sum().clamp(min=1e-6)
    return ce.mean()


def equal_opportunity_logit_gap_loss(
    bin_logits: torch.Tensor,
    bin_targets: torch.Tensor,
    group_ids: torch.Tensor,
    min_count: int = 3,
) -> torch.Tensor:
    """Differentiable Equal-Opportunity + Equal-FAR logit mean gap penalty across demographic groups."""
    logits_1d = bin_logits.reshape(-1)
    t_1d = bin_targets.reshape(-1).float()
    g_1d = group_ids.reshape(-1).long()
    valid = (t_1d >= 0.0) & (g_1d >= 0)
    if not torch.any(valid):
        return logits_1d.sum() * 0.0

    pos_mask = valid & (t_1d >= 0.5)
    neg_mask = valid & (t_1d < 0.5)
    uniq_groups = torch.unique(g_1d[valid]).tolist()

    pos_means: list[torch.Tensor] = []
    neg_means: list[torch.Tensor] = []
    for g in uniq_groups:
        gm_pos = pos_mask & (g_1d == g)
        if int(gm_pos.sum().item()) >= min_count:
            pos_means.append(logits_1d[gm_pos].mean())
        gm_neg = neg_mask & (g_1d == g)
        if int(gm_neg.sum().item()) >= min_count:
            neg_means.append(logits_1d[gm_neg].mean())

    loss = logits_1d.sum() * 0.0
    if len(pos_means) >= 2:
        pairs_p = [
            (pos_means[i] - pos_means[j]) ** 2
            for i in range(len(pos_means))
            for j in range(i + 1, len(pos_means))
        ]
        loss = loss + torch.stack(pairs_p).mean()
    if len(neg_means) >= 2:
        pairs_n = [
            (neg_means[i] - neg_means[j]) ** 2
            for i in range(len(neg_means))
            for j in range(i + 1, len(neg_means))
        ]
        loss = loss + 0.5 * torch.stack(pairs_n).mean()
    return loss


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
    if pred.shape[0] < 4:
        return F.smooth_l1_loss(pred, target)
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
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Proper class-weighted Focal Loss using unweighted target probabilities p_t.

    Computes `pt = exp(-ce_unweighted)` BEFORE applying `class_weights` and optional
    `sample_weights` (e.g. gender-balanced distress weights), preventing `p_t ** w_y` distortion.
    """
    ce_unweighted = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce_unweighted).clamp(min=1e-7, max=1.0)
    focal_term = ((1.0 - pt) ** gamma) * ce_unweighted
    total_w = torch.ones_like(focal_term)
    if class_weights is not None:
        total_w = total_w * class_weights[targets]
    if sample_weights is not None:
        total_w = total_w * sample_weights
    return (total_w * focal_term).sum() / total_w.sum().clamp(min=1e-6)


def coarse_aware_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mode_ids: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.04,
) -> torch.Tensor:
    """5-class CE with marginalized coarse supervision for IITKGP sad/fear (zero RMS leakage).

    mode_ids:
      0 = fine_5class (standard label-smoothed weighted CE)
      1 = coarse_sad_resigned_distressed: -log(p_resigned + p_distressed)
      2 = coarse_fear_stressed_distressed: -log(p_stressed + p_distressed)
    """
    ce_fine = F.cross_entropy(logits, targets, reduction="none", label_smoothing=label_smoothing)
    probs = torch.softmax(logits, dim=-1)
    loss_sad = -torch.log((probs[:, 3] + probs[:, 4]).clamp(min=1e-7))
    loss_fear = -torch.log((probs[:, 1] + probs[:, 4]).clamp(min=1e-7))

    per_item = torch.where(
        mode_ids == 1,
        loss_sad,
        torch.where(mode_ids == 2, loss_fear, ce_fine),
    )

    total_w = torch.ones_like(per_item)
    if class_weights is not None:
        cw = torch.where(
            mode_ids == 0,
            class_weights[targets],
            torch.ones_like(per_item),
        )
        total_w = total_w * cw
    if sample_weights is not None:
        total_w = total_w * sample_weights
    return (total_w * per_item).sum() / total_w.sum().clamp(min=1e-6)


def balanced_masked_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.04,
) -> torch.Tensor:
    """Masked balanced CE loss (e.g. fine-labeled EN 5-class head without coarse IITKGP overlap)."""
    m = mask.bool().reshape(-1)
    if not torch.any(m):
        return logits.sum() * 0.0
    l_m = logits[m]
    t_m = targets[m]
    ce = F.cross_entropy(l_m, t_m, reduction="none", label_smoothing=label_smoothing)
    total_w = torch.ones_like(ce)
    if class_weights is not None:
        total_w = total_w * class_weights[t_m]
    if sample_weights is not None:
        total_w = total_w * sample_weights.reshape(-1)[m]
    return (total_w * ce).sum() / total_w.sum().clamp(min=1e-6)


def speaker_paired_margin_loss(
    bin_logits: torch.Tensor,
    speaker_ids: torch.Tensor,
    pos_mask: torch.Tensor,
    neg_mask: torch.Tensor,
    margin: float = 0.85,
) -> torch.Tensor:
    """Within-speaker ranking loss forcing e.g. Hindi sad > Hindi neutral for the same voice."""
    l1 = bin_logits.reshape(-1)
    p_idx = torch.nonzero(pos_mask.bool().reshape(-1), as_tuple=False).reshape(-1)
    n_idx = torch.nonzero(neg_mask.bool().reshape(-1), as_tuple=False).reshape(-1)
    if len(p_idx) == 0 or len(n_idx) == 0:
        return l1.sum() * 0.0
    same_spk = speaker_ids[p_idx].unsqueeze(1) == speaker_ids[n_idx].unsqueeze(0)
    if not torch.any(same_spk):
        return l1.sum() * 0.0
    diff = l1[p_idx].unsqueeze(1) - l1[n_idx].unsqueeze(0)
    hinge = F.relu(margin - diff)[same_spk]
    return hinge.mean()


class HindiEmotionAuxHead(nn.Module):
    """Train-time-only dedicated 6-class Hindi auxiliary head (dropped before ONNX export).

    Supervises raw IITKGP-SEHSC Hindi emotions (neutral, happy, angry, disgust, fearful, sad)
    directly on the shared bottleneck `z` so Indian prosody enriches `z` without dumping
    sad/fear probability mass into 5-class `distressed` or collapsing `resigned`/`stressed`.
    """

    def __init__(self, bottleneck_dim: int, n_classes: int = 6) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(bottleneck_dim),
            nn.Linear(bottleneck_dim, n_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)


class TeacherEmbedProjector(nn.Module):
    """Train-time-only student bottleneck -> SSL teacher embedding projector (dropped before ONNX)."""

    def __init__(self, bottleneck_dim: int, teacher_dim: int = 1024) -> None:
        super().__init__()
        hidden = max(bottleneck_dim * 2, 256)
        self.net = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, teacher_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(z), p=2, dim=-1)


class TeacherADVHead(nn.Module):
    """Train-time-only [Arousal, Dominance, Valence] teacher distillation head (dropped before ONNX)."""

    def __init__(self, bottleneck_dim: int) -> None:
        super().__init__()
        self.head = nn.Linear(bottleneck_dim, 3)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(z))


def cosine_distill_loss(
    pred_emb_norm: torch.Tensor,
    target_emb_norm: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cosine similarity distillation loss (1 - cos_sim) between normalized student & teacher embeddings."""
    cos = (pred_emb_norm * target_emb_norm).sum(dim=-1)
    loss = 1.0 - cos
    if sample_weights is not None:
        w = sample_weights.reshape(-1)
        return (w * loss).sum() / w.sum().clamp(min=1e-6)
    return loss.mean()


def kl_distill_5cls_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    mask: torch.Tensor,
    temp: float = 2.0,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Temperature-scaled Hinton KL distillation onto student 5-class logits (zeros on masked rows)."""
    m = mask.bool().reshape(-1)
    if not torch.any(m):
        return student_logits.sum() * 0.0
    sl = student_logits[m] / float(temp)
    tp = teacher_probs[m].clamp(min=1e-6)
    tp = tp / tp.sum(dim=-1, keepdim=True)
    if temp != 1.0:
        tp = torch.pow(tp, 1.0 / float(temp))
        tp = tp / tp.sum(dim=-1, keepdim=True)
    log_p = F.log_softmax(sl, dim=-1)
    kl = F.kl_div(log_p, tp, reduction="none").sum(dim=-1).clamp(min=0.0) * (float(temp) ** 2)
    if sample_weights is not None:
        w = sample_weights.reshape(-1)[m]
        return (w * kl).sum() / w.sum().clamp(min=1e-6)
    return kl.mean()


def binary_distress_loss(
    bin_logits: torch.Tensor,
    bin_targets: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    pos_weight: float = 2.0,
) -> torch.Tensor:
    """Masked binary distress BCE loss supporting soft targets in [0, 1] (ignores targets < 0)."""
    logits_1d = bin_logits.reshape(-1)
    targets_1d = bin_targets.reshape(-1).float()
    valid = targets_1d >= 0.0
    if not torch.any(valid):
        return logits_1d.sum() * 0.0
    l_v = logits_1d[valid]
    t_v = targets_1d[valid]
    bce = F.binary_cross_entropy_with_logits(l_v, t_v, reduction="none")
    w = 1.0 + (pos_weight - 1.0) * t_v
    if sample_weights is not None:
        w = w * sample_weights.reshape(-1)[valid]
    return (w * bce).sum() / w.sum().clamp(min=1e-6)


def top_hard_neg_pauc_loss(
    bin_logits: torch.Tensor,
    bin_targets: torch.Tensor,
    top_frac: float = 0.12,
    margin: float = 1.25,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pairwise partial-AUC ranking loss against the top hardest non-distress examples per batch."""
    logits_1d = bin_logits.reshape(-1).float()
    t_1d = bin_targets.reshape(-1).float()
    pos_m = t_1d >= 0.50
    neg_m = (t_1d >= 0.0) & (t_1d < 0.25)
    n_pos = int(pos_m.sum().item())
    n_neg = int(neg_m.sum().item())
    if n_pos == 0 or n_neg < 2:
        return logits_1d.sum() * 0.0

    l_pos = logits_1d[pos_m]
    l_neg = logits_1d[neg_m]
    k_hard = max(2, min(n_neg, int(math.ceil(n_neg * float(top_frac)))))
    hard_neg, _ = torch.topk(l_neg, k=k_hard, largest=True, sorted=False)
    diff = l_pos.unsqueeze(1) - hard_neg.unsqueeze(0)
    pair_loss = F.softplus(float(margin) - diff)
    if sample_weights is not None:
        w_pos = sample_weights.reshape(-1)[pos_m].float().clamp(min=0.1)
        return (pair_loss.mean(dim=1) * w_pos).sum() / w_pos.sum().clamp(min=1e-6)
    return pair_loss.mean()


def spec_augment_logmel(
    mel: torch.Tensor,
    max_freq_mask: int = 8,
    max_time_mask: int = 24,
) -> torch.Tensor:
    """Vectorized training-only SpecAugment coherently across all channels of [B, C, 64, 251]."""
    out = mel.clone()
    _, _, n_f, n_t = out.shape
    f_w = int(torch.randint(0, max_freq_mask + 1, (1,), device=mel.device).item())
    if f_w > 0:
        f0 = int(torch.randint(0, max(n_f - f_w, 1), (1,), device=mel.device).item())
        out[:, :, f0 : f0 + f_w, :] = 0.0
    t_w = int(torch.randint(0, max_time_mask + 1, (1,), device=mel.device).item())
    if t_w > 0:
        t0 = int(torch.randint(0, max(n_t - t_w, 1), (1,), device=mel.device).item())
        out[:, :, :, t0 : t0 + t_w] = 0.0
    return out


class Tier0EGemapsMLP(nn.Module):
    """Tier-0 fast CPU model: 93-d Prior-Clamped Dual-Stream eGeMAPS -> A/V + 5 states + Binary Distress."""

    def __init__(
        self,
        in_dim: int = 93,
        bottleneck_dim: int = 128,
        n_classes: int = 5,
        sanitize_features: bool = False,
    ) -> None:
        super().__init__()
        self.sanitize_features = bool(sanitize_features)
        self.register_buffer(
            "sanitizer_mat",
            torch.from_numpy(build_egemaps_sanitizer_matrix(in_dim)),
        )
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 192),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.glu_val = nn.Linear(192, 192)
        self.glu_gate = nn.Linear(192, 192)
        self.glu_drop = nn.Dropout(0.20)
        self.out_proj = nn.Sequential(
            nn.Linear(192, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )
        self.av_head = nn.Linear(bottleneck_dim, 2)
        self.cls_head = nn.Linear(bottleneck_dim, n_classes)
        self.distress_head = nn.Linear(bottleneck_dim, 1)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("distress_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("distress_bias", torch.tensor(0.0, dtype=torch.float32))

    def forward_with_bottleneck(
        self, egemaps_93: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_in = F.linear(egemaps_93, self.sanitizer_mat) if self.sanitize_features else egemaps_93
        h = self.in_proj(x_in)
        h = h + self.glu_drop(self.glu_val(h) * torch.sigmoid(self.glu_gate(h)))
        z = self.out_proj(h)
        av = torch.tanh(self.av_head(z))
        cls_logits = self.cls_head(z)
        distress_logit = self.distress_head(z)
        return av, cls_logits, distress_logit, z

    def forward(self, egemaps_93: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        av, cls_logits, distress_logit, _ = self.forward_with_bottleneck(egemaps_93)
        probs = torch.softmax(cls_logits / self.temperature.clamp(min=0.1), dim=-1)
        p_dis = torch.sigmoid(distress_logit / self.distress_temp.clamp(min=0.1) + self.distress_bias)
        return av, probs, p_dis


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


def compute_ece_and_distress_brier(
    probs: torch.Tensor,
    targets: torch.Tensor,
    n_bins: int = 10,
    distress_idx: int = 4,
) -> dict[str, float]:
    """Compute 5-class Expected Calibration Error (ECE) and binary Distress Brier score."""
    p = probs.detach().cpu().float()
    y = targets.detach().cpu().long()
    conf, pred = p.max(dim=-1)
    acc = (pred == y).float()
    ece = 0.0
    boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    for b_i in range(n_bins):
        lo, hi = boundaries[b_i], boundaries[b_i + 1]
        mask = (conf >= lo) & (conf <= hi if b_i == n_bins - 1 else conf < hi)
        if mask.any():
            ece += float(mask.float().mean().item()) * abs(
                float(acc[mask].mean().item()) - float(conf[mask].mean().item())
            )
    y_dis = (y == distress_idx).float()
    p_dis = p[:, distress_idx]
    brier = float(((p_dis - y_dis) ** 2).mean().item())
    return {"ece_5class": round(ece, 4), "distress_brier": round(brier, 4)}


def _smooth_temp(raw_t: torch.Tensor, t_min: float = 0.2, t_max: float = 5.0) -> torch.Tensor:
    """Smooth C-infinity parameterization onto (t_min, t_max) avoiding zero-gradient .clamp() traps."""
    return t_min + (t_max - t_min) * torch.sigmoid(raw_t)


def apply_calibration_to_head(
    model: nn.Module,
    val_logits: torch.Tensor,
    val_targets: torch.Tensor,
    l2_bias: float = 5e-3,
    fit_bias: bool = False,
    t_min: float = 1.0,
) -> dict[str, float | list[float]]:
    """Calibrate scalar temperature T (and optional L2 prior-bias) on validation speakers."""
    logits_cpu = val_logits.detach().cpu().float()
    targets_cpu = val_targets.detach().cpu().long()
    n_classes = logits_cpu.shape[-1]

    pre_metrics = compute_ece_and_distress_brier(torch.softmax(logits_cpu, dim=-1), targets_cpu)

    t_init = max(1.0, t_min + 0.05)
    init_raw = math.log((t_init - t_min) / max(5.0 - t_init, 1e-4))
    raw_t = nn.Parameter(torch.tensor([init_raw], dtype=torch.float32))
    raw_b = nn.Parameter(torch.zeros(n_classes, dtype=torch.float32))
    params = [raw_t, raw_b] if fit_bias else [raw_t]
    opt = torch.optim.LBFGS(params, lr=0.25, max_iter=80, line_search_fn="strong_wolfe")

    def _closure():
        opt.zero_grad()
        t = _smooth_temp(raw_t, t_min=t_min)
        b_zero_mean = (raw_b - raw_b.mean()) if fit_bias else torch.zeros_like(raw_b)
        cal_logits = (logits_cpu / t) + b_zero_mean
        loss = (
            F.cross_entropy(cal_logits, targets_cpu)
            + (l2_bias * (b_zero_mean ** 2).sum() if fit_bias else 0.0)
            + 1e-3 * ((t - 1.0) ** 2).squeeze()
        )
        loss.backward()
        return loss

    opt.step(_closure)

    with torch.no_grad():
        t_val = float(_smooth_temp(raw_t, t_min=t_min).item())
        b_cal = (raw_b - raw_b.mean()).detach() if fit_bias else torch.zeros(n_classes, dtype=torch.float32)
        if fit_bias and hasattr(model, "cls_head") and getattr(model.cls_head, "bias", None) is not None:
            dev = model.cls_head.bias.device
            # Fold prior-correction bias into cls_head.bias: (logits + T * b_cal) / T == logits / T + b_cal
            model.cls_head.bias.add_((b_cal * t_val).to(dev))
        if hasattr(model, "temperature"):
            model.temperature.fill_(t_val)
        post_probs = torch.softmax((logits_cpu / t_val) + b_cal, dim=-1)
        post_metrics = compute_ece_and_distress_brier(post_probs, targets_cpu)

    return {
        "temperature": round(t_val, 4),
        "prior_bias_shift": [round(float(x), 4) for x in b_cal.tolist()],
        "pre_ece_5class": pre_metrics["ece_5class"],
        "post_ece_5class": post_metrics["ece_5class"],
        "pre_distress_brier": pre_metrics["distress_brier"],
        "post_distress_brier": post_metrics["distress_brier"],
    }


def calibrate_multitask_heads(
    model: nn.Module,
    val_cls_logits: torch.Tensor,
    val_targets: torch.Tensor,
    val_fine_mask: torch.Tensor,
    val_bin_logits: torch.Tensor,
    val_bin_targets: torch.Tensor,
    l2_bias: float = 5e-3,
) -> dict[str, float | list[float]]:
    """Calibrate 5-class head (temp-only, t_min=1.0, preserving balanced argmax UAR) & binary distress head (Platt)."""
    fine_m = val_fine_mask.detach().cpu().bool()
    cls_cal = apply_calibration_to_head(
        model,
        val_cls_logits[fine_m],
        val_targets[fine_m],
        l2_bias=l2_bias,
        fit_bias=False,
        t_min=1.0,
    )

    bin_l = val_bin_logits.detach().cpu().float().reshape(-1)
    bin_t_raw = val_bin_targets.detach().cpu().float().reshape(-1)
    # Include EN 0/1 targets and HI neutral/angry (0.0) + sad (>=0.65), excluding ambiguous 0.55 fear
    valid_b = (bin_t_raw == 0.0) | (bin_t_raw >= 0.65)
    if not torch.any(valid_b):
        valid_b = bin_t_raw >= 0.0
    bl = bin_l[valid_b]
    bt = (bin_t_raw[valid_b] >= 0.5).float()

    pre_p = torch.sigmoid(bl)
    pre_brier = float(((pre_p - bt) ** 2).mean().item())

    t_b_min = 0.5
    init_raw = math.log((1.0 - t_b_min) / (5.0 - 1.0))
    raw_td = nn.Parameter(torch.tensor([init_raw], dtype=torch.float32))
    raw_bd = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    opt_b = torch.optim.LBFGS([raw_td, raw_bd], lr=0.25, max_iter=80, line_search_fn="strong_wolfe")

    def _closure_bin():
        opt_b.zero_grad()
        td = _smooth_temp(raw_td, t_min=t_b_min)
        loss = (
            F.binary_cross_entropy_with_logits((bl / td) + raw_bd, bt)
            + 1e-3 * ((td - 1.0) ** 2).squeeze()
            + 1e-3 * (raw_bd ** 2).squeeze()
        )
        loss.backward()
        return loss

    opt_b.step(_closure_bin)
    with torch.no_grad():
        td_val = float(_smooth_temp(raw_td, t_min=t_b_min).item())
        bd_val = float(raw_bd.item())
        post_p = torch.sigmoid((bl / td_val) + bd_val)
        post_brier = float(((post_p - bt) ** 2).mean().item())
        if hasattr(model, "distress_temp"):
            model.distress_temp.fill_(td_val)
        if hasattr(model, "distress_bias"):
            model.distress_bias.fill_(bd_val)

    from sklearn.metrics import average_precision_score

    bt_np = bt.numpy()
    pr_auc = float(average_precision_score(bt_np, post_p.numpy())) if len(np.unique(bt_np)) > 1 else 0.0
    return {
        **cls_cal,
        "distress_temp": round(td_val, 4),
        "distress_bias": round(bd_val, 4),
        "pre_bin_distress_brier": round(pre_brier, 4),
        "post_bin_distress_brier": round(post_brier, 4),
        "val_bin_distress_pr_auc": round(pr_auc, 4),
    }


def fit_platt_1d(
    logits: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    t_min: float = 0.5,
) -> tuple[float, float, float, float]:
    """Fit 2-parameter Platt scaling `(temp, bias)` on 1-D binary logits using L-BFGS."""
    bl = torch.as_tensor(logits, dtype=torch.float32).reshape(-1).cpu()
    bt = torch.as_tensor(targets, dtype=torch.float32).reshape(-1).cpu()
    pre_p = torch.sigmoid(bl)
    pre_brier = float(((pre_p - bt) ** 2).mean().item())

    init_raw = math.log((1.0 - t_min) / (5.0 - 1.0))
    raw_td = nn.Parameter(torch.tensor([init_raw], dtype=torch.float32))
    raw_bd = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    opt = torch.optim.LBFGS([raw_td, raw_bd], lr=0.25, max_iter=80, line_search_fn="strong_wolfe")

    def _closure():
        opt.zero_grad()
        td = _smooth_temp(raw_td, t_min=t_min)
        loss = (
            F.binary_cross_entropy_with_logits((bl / td) + raw_bd, bt)
            + 1e-3 * ((td - 1.0) ** 2).squeeze()
            + 1e-3 * (raw_bd ** 2).squeeze()
        )
        loss.backward()
        return loss

    opt.step(_closure)
    with torch.no_grad():
        td_val = float(_smooth_temp(raw_td, t_min=t_min).item())
        bd_val = float(raw_bd.item())
        post_p = torch.sigmoid((bl / td_val) + bd_val)
        post_brier = float(((post_p - bt) ** 2).mean().item())
    return td_val, bd_val, pre_brier, post_brier


def update_bn_stats(
    model: nn.Module,
    X_tr_np: np.ndarray,
    M_tr_np: np.ndarray | None,
    device: torch.device,
    batch_size: int = 128,
) -> None:
    """Recompute clean BatchNorm running statistics after EMA weight loading (prevents BN drift)."""
    bn_mods = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if not bn_mods:
        return
    momenta: dict[nn.Module, float | None] = {}
    for m in bn_mods:
        m.reset_running_stats()
        momenta[m] = m.momentum
        m.momentum = None  # Exact cumulative moving average across the clean pass
    was_training = model.training
    model.train()
    with torch.no_grad():
        for i in range(0, len(X_tr_np), batch_size):
            xb = torch.from_numpy(X_tr_np[i : i + batch_size].astype(np.float32)).to(device)
            if M_tr_np is not None:
                mb = torch.from_numpy(M_tr_np[i : i + batch_size].astype(np.float32)).to(device)
                model.forward_with_bottleneck(xb, mb)
            else:
                model.forward_with_bottleneck(xb)
    for m, mom in momenta.items():
        m.momentum = mom
    model.train(was_training)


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
            output_names=["av", "probs", "p_distress_bin"],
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
    """Channel Squeeze-and-Excitation block for frequency/channel reweighting."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class _SEResBlock2d(nn.Module):
    """Depthwise-Separable 2D Conv block with Squeeze-Excitation, GroupNorm & residual shortcut."""

    def __init__(self, in_c: int, out_c: int, stride: tuple[int, int] = (2, 2)) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, bias=False),
            nn.GroupNorm(8, in_c),
            nn.GELU(),
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
            nn.GroupNorm(8, out_c),
        )
        self.se = _SEBlock2d(out_c, reduction=8)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(8, out_c),
            )
            if (in_c != out_c or stride != (1, 1))
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.se(self.conv(x)) + self.skip(x))


class DualBranchAcousticNet(nn.Module):
    """Native 8 kHz Dual-Branch v4 Acoustic Model:
    - Branch A: Residual Gated eGeMAPS (93-d, optional pitch-relative/codec sanitizer)
    - Branch B: 3-ch [Log-Mel, PCEN, PCEN Delta] GroupNorm SE-ResNet + BiGRU + Concat 4-head Attentive Stats Pool
    - Gated Cross-Modal Fusion -> A/V + 5-state + Calibrated Binary Distress Head.
    """

    def __init__(
        self,
        egemaps_dim: int = 93,
        in_mel_channels: int = 3,
        bottleneck_dim: int = 160,
        n_classes: int = 5,
        sanitize_features: bool = False,
    ) -> None:
        super().__init__()
        self.in_mel_channels = in_mel_channels
        self.sanitize_features = bool(sanitize_features)
        self.register_buffer(
            "sanitizer_mat",
            torch.from_numpy(build_egemaps_sanitizer_matrix(egemaps_dim)),
        )
        # Branch B: [B, C, 64, 251] -> [B, 128, 4, 32]
        self.spec_cnn = nn.Sequential(
            nn.Conv2d(in_mel_channels, 32, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            _SEResBlock2d(32, 64, stride=(2, 2)),
            _SEResBlock2d(64, 96, stride=(2, 2)),
            _SEResBlock2d(96, 128, stride=(2, 1)),
        )
        # Preserve 4 coarse frequency bands (128 * 4 = 512) -> 128-d per frame
        self.freq_proj = nn.Sequential(
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.spec_gru = nn.GRU(128, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.spec_attn = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 4))
        # Concatenate all 4 attention heads' mean + std: 4 * 128 * 2 = 1024 -> 128
        self.spec_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        # Branch A: Residual Gated 93-d eGeMAPS
        self.eg_in = nn.Sequential(
            nn.LayerNorm(egemaps_dim),
            nn.Linear(egemaps_dim, 192),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.eg_val = nn.Linear(192, 192)
        self.eg_gate = nn.Linear(192, 192)
        self.eg_drop = nn.Dropout(0.20)
        self.eg_out = nn.Sequential(
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        # Gated Cross-Modal Fusion
        self.fuse_gate = nn.Linear(256, 128)
        self.fusion = nn.Sequential(
            nn.Linear(384, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.av_head = nn.Linear(bottleneck_dim, 2)
        self.cls_head = nn.Linear(bottleneck_dim, n_classes)
        self.distress_head = nn.Linear(bottleneck_dim, 1)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("distress_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("distress_bias", torch.tensor(0.0, dtype=torch.float32))

    def forward_with_bottleneck(
        self,
        egemaps_93: torch.Tensor,
        logmel_8k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.spec_cnn(logmel_8k)  # [B, 128, 4, T']
        bsz, ch, fr, tm = f.shape
        f_seq = self.freq_proj(f.permute(0, 3, 1, 2).reshape(bsz, tm, ch * fr))  # [B, T', 128]
        h_seq, _ = self.spec_gru(f_seq)  # [B, T', 128]
        # Multi-head attentive statistics pooling (4 heads concatenated!)
        w = torch.softmax(self.spec_attn(h_seq), dim=1)  # [B, T', 4]
        mean = torch.einsum("bth,btc->bhc", w, h_seq)  # [B, 4, 128]
        diff = h_seq.unsqueeze(2) - mean.unsqueeze(1)  # [B, T', 4, 128]
        var = (w.unsqueeze(-1) * (diff * diff)).sum(dim=1)  # [B, 4, 128]
        std = torch.sqrt(torch.clamp(var, min=1e-6))
        z_b = self.spec_proj(torch.cat([mean.reshape(bsz, -1), std.reshape(bsz, -1)], dim=-1))

        x_eg = F.linear(egemaps_93, self.sanitizer_mat) if self.sanitize_features else egemaps_93
        ea = self.eg_in(x_eg)
        ea = ea + self.eg_drop(self.eg_val(ea) * torch.sigmoid(self.eg_gate(ea)))
        z_a = self.eg_out(ea)

        g = torch.sigmoid(self.fuse_gate(torch.cat([z_a, z_b], dim=-1)))
        z = self.fusion(torch.cat([z_a * g, z_b * (1.0 - g), z_a + z_b], dim=-1))
        av = torch.tanh(self.av_head(z))
        cls_logits = self.cls_head(z)
        distress_logit = self.distress_head(z)
        return av, cls_logits, distress_logit, z

    def forward(
        self, egemaps_93: torch.Tensor, logmel_8k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        av, cls_logits, distress_logit, _ = self.forward_with_bottleneck(egemaps_93, logmel_8k)
        probs = torch.softmax(cls_logits / self.temperature.clamp(min=0.1), dim=-1)
        p_dis = torch.sigmoid(distress_logit / self.distress_temp.clamp(min=0.1) + self.distress_bias)
        return av, probs, p_dis


def export_dual_branch_onnx(model: nn.Module, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    m_cpu = model.eval().cpu()
    dummy_eg = torch.randn(1, 93, dtype=torch.float32)
    dummy_mel = torch.randn(1, model.in_mel_channels, 64, 251, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            m_cpu,
            (dummy_eg, dummy_mel),
            str(out),
            input_names=["egemaps_93", "logmel_8k"],
            output_names=["av", "probs", "p_distress_bin"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    return out


class _ExplicitMHSA(nn.Module):
    """Explicit ONNX-friendly Multi-Head Self-Attention (zero sdpa export ambiguity)."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # [B, H, T, Dh]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(bsz, seq_len, self.d_model)
        return self.out_proj(ctx)


class _ConformerBlock(nn.Module):
    """Macaron Conformer block: half-FFN -> MHSA -> GLU-DWConv -> half-FFN -> LayerNorm."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        conv_kernel: int = 15,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.ff1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.ln_attn = nn.LayerNorm(d_model)
        self.attn = _ExplicitMHSA(d_model, n_heads=n_heads, dropout=dropout)
        self.attn_drop = nn.Dropout(dropout)
        self.ln_conv = nn.LayerNorm(d_model)
        self.conv_mod = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, kernel_size=1),
            nn.GLU(dim=1),
            nn.Conv1d(
                d_model,
                d_model,
                kernel_size=conv_kernel,
                padding=conv_kernel // 2,
                groups=d_model,
                bias=False,
            ),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.ff2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn_drop(self.attn(self.ln_attn(x)))
        xc = self.ln_conv(x).transpose(1, 2)
        x = x + self.conv_mod(xc).transpose(1, 2)
        return self.ln_out(x + 0.5 * self.ff2(x))


class SpecConformerDualBranchNet(nn.Module):
    """v6.0 High-Capacity 8 kHz Dual-Branch Acoustic Model (~20 ms CPU FP32 ONNX):
    - Branch B: Multi-scale 2D SE-ResNet stem (8 sub-bands x 63 frames) + 4-layer Macaron
      Conformer (`d=256`) + 4-head Concatenated Attentive Statistics Pooling.
    - Branch A: Sanitized 93-d eGeMAPS Residual Gated GLU MLP.
    - Task-Decoupled Adapters: separate 5-class & low-FPR binary distress adapters on shared bottleneck.
    """

    def __init__(
        self,
        egemaps_dim: int = 93,
        in_mel_channels: int = 3,
        d_model: int = 256,
        n_layers: int = 4,
        bottleneck_dim: int = 256,
        n_classes: int = 5,
        sanitize_features: bool = True,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_mel_channels = in_mel_channels
        self.d_model = int(d_model)
        self.bottleneck_dim = int(bottleneck_dim)
        self.sanitize_features = bool(sanitize_features)
        self.register_buffer(
            "sanitizer_mat",
            torch.from_numpy(build_egemaps_sanitizer_matrix(egemaps_dim)),
        )

        # Branch B: [B, C, 64, 251] -> [B, 192, 8, 63]
        self.spec_stem = nn.Sequential(
            nn.Conv2d(in_mel_channels, 64, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            _SEResBlock2d(64, 128, stride=(2, 2)),
            _SEResBlock2d(128, 192, stride=(2, 1)),
        )
        self.freq_proj = nn.Sequential(
            nn.Linear(192 * 8, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_enc = nn.Parameter(torch.zeros(1, 63, d_model))
        nn.init.trunc_normal_(self.pos_enc, std=0.02)
        self.conformer_blocks = nn.ModuleList(
            [_ConformerBlock(d_model=d_model, n_heads=4, conv_kernel=15, dropout=0.15) for _ in range(n_layers)]
        )
        self.spec_attn = nn.Sequential(nn.Linear(d_model, 64), nn.Tanh(), nn.Linear(64, 4))
        self.spec_proj = nn.Sequential(
            nn.LayerNorm(4 * d_model * 2),
            nn.Linear(4 * d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Branch A: Sanitized 93-d eGeMAPS Residual Gated GLU MLP
        self.eg_in = nn.Sequential(
            nn.LayerNorm(egemaps_dim),
            nn.Linear(egemaps_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.eg_val = nn.Linear(256, 256)
        self.eg_gate = nn.Linear(256, 256)
        self.eg_drop = nn.Dropout(0.15)
        self.eg_out = nn.Sequential(
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Gated Cross-Modal Fusion -> z [B, bottleneck_dim]
        self.fuse_gate = nn.Linear(d_model * 2, d_model)
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Task-decoupled output adapters + heads
        self.av_head = nn.Linear(bottleneck_dim, 2)
        self.cls_adapter = nn.Sequential(
            nn.Linear(bottleneck_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.cls_head = nn.Linear(128, n_classes)
        self.distress_adapter = nn.Sequential(
            nn.Linear(bottleneck_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.distress_head = nn.Linear(128, 1)

        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("distress_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("distress_bias", torch.tensor(0.0, dtype=torch.float32))

    def forward_with_bottleneck(
        self,
        egemaps_93: torch.Tensor,
        logmel_8k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.spec_stem(logmel_8k)  # [B, 192, 8, 63]
        bsz, ch, fr, tm = f.shape
        x_seq = self.freq_proj(f.permute(0, 3, 1, 2).reshape(bsz, tm, ch * fr))
        x_seq = x_seq + self.pos_enc[:, :tm, :]
        for blk in self.conformer_blocks:
            x_seq = blk(x_seq)

        w = torch.softmax(self.spec_attn(x_seq), dim=1)  # [B, T', 4]
        mean = torch.einsum("bth,btc->bhc", w, x_seq)  # [B, 4, D]
        diff = x_seq.unsqueeze(2) - mean.unsqueeze(1)  # [B, T', 4, D]
        var = (w.unsqueeze(-1) * (diff * diff)).sum(dim=1)
        std = torch.sqrt(torch.clamp(var, min=1e-6))
        z_b = self.spec_proj(torch.cat([mean.reshape(bsz, -1), std.reshape(bsz, -1)], dim=-1))

        x_eg = F.linear(egemaps_93, self.sanitizer_mat) if self.sanitize_features else egemaps_93
        ea = self.eg_in(x_eg)
        ea = ea + self.eg_drop(self.eg_val(ea) * torch.sigmoid(self.eg_gate(ea)))
        z_a = self.eg_out(ea)

        g = torch.sigmoid(self.fuse_gate(torch.cat([z_a, z_b], dim=-1)))
        z = self.fusion(torch.cat([z_a * g, z_b * (1.0 - g), z_a + z_b], dim=-1))

        av = torch.tanh(self.av_head(z))
        cls_logits = self.cls_head(self.cls_adapter(z))
        distress_logit = self.distress_head(self.distress_adapter(z))
        return av, cls_logits, distress_logit, z

    def forward(
        self, egemaps_93: torch.Tensor, logmel_8k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        av, cls_logits, distress_logit, _ = self.forward_with_bottleneck(egemaps_93, logmel_8k)
        probs = torch.softmax(cls_logits / self.temperature.clamp(min=0.1), dim=-1)
        p_dis = torch.sigmoid(distress_logit / self.distress_temp.clamp(min=0.1) + self.distress_bias)
        return av, probs, p_dis
