"""Pure-CSK: Training-Free Partial-Coverage Vision-Language Adaptation.

Minimal, self-contained PyTorch implementation of Pure Calibrated Subspace
Kernel (Pure-CSK) from:
"The Seen-Only Validation Paradox in Training-Free Vision-Language Adaptation:
 Decoupling Regression and Gating"

Requires only frozen L2-normalized CLIP image/text embeddings. Zero gradient
updates, zero unseen images, and zero unseen validation labels are used.
"""
from __future__ import annotations

import torch
from torch.nn.functional import normalize, one_hot

# Shot-indexed subspace and kernel anchors: (alpha, beta_raw, r_rank)
SHOT_ANCHORS = {
    1:  (0.30, 20.0, 64),
    2:  (0.40, 10.0, 96),
    4:  (0.50,  5.0, 128),
    8:  (0.60,  3.0, 192),
    16: (0.70,  2.0, 256),
}

# Dataset-specific IGT temperatures (default 50.0)
IGT_TEMPERATURES = {
    "flowers102": 100.0,
    "imagenet": 1.0,
}

# Candidate residual weights ordered most-conservative-first
WEIGHT_GRID = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)


def interp_shot_params(shots_eff: float) -> tuple[float, float, int]:
    """Piecewise-linear interpolation of (alpha, beta_raw, r_rank)."""
    s = max(1.0, min(16.0, float(shots_eff)))
    keys = sorted(SHOT_ANCHORS.keys())
    if int(round(s)) in SHOT_ANCHORS and abs(s - round(s)) < 1e-6:
        return SHOT_ANCHORS[int(round(s))]
    for a, b in zip(keys[:-1], keys[1:]):
        if a <= s <= b:
            t = (s - a) / (b - a)
            pa, pb = SHOT_ANCHORS[a], SHOT_ANCHORS[b]
            return (
                pa[0] + t * (pb[0] - pa[0]),
                pa[1] + t * (pb[1] - pa[1]),
                int(round(pa[2] + t * (pb[2] - pa[2]))),
            )
    return SHOT_ANCHORS[1]


def _spd_solve_inplace(k_mat: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve SPD system k_mat @ X = rhs using Cholesky with LU fallback."""
    chol, info = torch.linalg.cholesky_ex(k_mat)
    if int(info.max()) == 0:
        return torch.cholesky_solve(rhs, chol)
    return torch.linalg.solve(k_mat, rhs)


def compute_igt_prototypes(
    support_keys: torch.Tensor,
    support_labels: torch.Tensor,
    prompts: torch.Tensor,
    prompt_mask: torch.Tensor,
    covered: torch.Tensor,
    gamma_igt: float = 50.0,
) -> torch.Tensor:
    """Aggregate per-class text prompts into unit-norm IGT prototypes.

    Seen classes weight prompts by cosine similarity to the class visual mean;
    unseen classes receive uniform weights over valid prompts.
    """
    num_classes = prompts.shape[0]
    support_mean = normalize(one_hot(support_labels, num_classes).float().T @ support_keys, dim=1)
    matching = (prompts * support_mean[:, None]).sum(dim=2)
    if not bool(covered.all()):
        valid_seen = matching[covered][prompt_mask[covered]]
        matching = matching.clone()
        matching[~covered] = valid_seen.mean()
    m_masked = matching.masked_fill(~prompt_mask, 0.0)
    row_norm = m_masked.norm(dim=1, keepdim=True).clamp(min=1e-8)
    weights = (gamma_igt * (m_masked / row_norm)).masked_fill(~prompt_mask, -torch.inf).softmax(dim=1)
    return normalize((weights[:, :, None] * prompts).sum(dim=1), dim=1)


def estimate_adaptive_beta_g(
    s_proj: torch.Tensor,
    labels: torch.Tensor,
    c_val: float = 4.0,
    q_other: float = 0.75,
    beta_min: float = 10.0,
    beta_max: float = 100.0,
) -> float:
    """Estimate decoupled gate bandwidth solely from seen support embeddings."""
    sim_ss = s_proj @ s_proj.T
    same_cls = labels[:, None] == labels[None, :]
    max_other = sim_ss.masked_fill(same_cls, -1.0).max(dim=1).values
    valid = max_other > -0.99
    if not bool(valid.any()):
        return 20.0
    m_other = float(torch.quantile(max_other[valid].float(), q_other).item())
    gap = max(1.0 - m_other, 0.02)
    return float(max(beta_min, min(beta_max, c_val / (2.0 * gap))))


def build_pure_csk_candidates(
    query: torch.Tensor,
    support_keys: torch.Tensor,
    support_labels: torch.Tensor,
    igt_prototypes: torch.Tensor,
    zs_cupl: torch.Tensor,
    covered: torch.Tensor,
    shots_eff: float,
    reg_krr: float = 0.05,
    tau_prior: float = 25.0,
    base_blend: float = 0.5,
    beta_floor: float = 2.0,
    gate_mode: str = "adaptive",
    gate_power: float = 2.0,
    c_val: float = 4.0,
    q_other: float = 0.75,
    beta_g_min: float = 10.0,
    beta_g_max: float = 100.0,
    clip_fallback: bool = True,
    zero_val: bool = False,
    fixed_w_0val: float = 0.2,
    return_meta: bool = False,
):
    """Build ordered Pure-CSK logit candidates for query embeddings.

    Args:
        query: [N_q, D] L2-normalized query embeddings (val queries can be prepended).
        support_keys: [N_s, D] L2-normalized labeled support embeddings.
        support_labels: [N_s] long tensor of seen class indices in [0, C).
        igt_prototypes: [C, D] L2-normalized IGT text prototypes.
        zs_cupl: [N_q, C] zero-shot CLIP-CuPL cosine logits (query @ text_cupl.T).
        covered: [C] bool mask indicating which classes appear in support.
        shots_eff: Effective shot count (N_s / |S|).
        gate_mode: "adaptive" (Pure-CSK), "shared" (beta_g = beta), or "none".
        clip_fallback: Prepend zs_cupl as candidate 0 for conservative tie-breaking.
        zero_val: If True, return a single prediction at fixed_w_0val.
    """
    num_classes = igt_prototypes.shape[0]
    alpha, beta_raw, r_rank = interp_shot_params(shots_eff)
    beta = max(beta_floor, beta_raw)

    # 1. Class-aligned subspace projection & base logits
    vh = torch.linalg.svd(igt_prototypes, full_matrices=False).Vh
    basis = vh[: min(r_rank, vh.shape[0])]

    def project(feat: torch.Tensor) -> torch.Tensor:
        par = (feat @ basis.T) @ basis
        return normalize(par + (1.0 - alpha) * (feat - par), dim=1)

    x_p = project(query)
    s_p = project(support_keys)
    t_p = project(igt_prototypes)
    zs_igt = query @ igt_prototypes.T
    base_logits = (1.0 - base_blend) * zs_igt + base_blend * (x_p @ t_p.T)

    # 2. Seen-only zero-sum kernel ridge residual
    prior_seen = torch.zeros(len(support_keys), num_classes, device=support_keys.device, dtype=s_p.dtype)
    prior_seen[:, covered] = (tau_prior * (s_p @ t_p[covered].T)).softmax(dim=1)
    rhs = one_hot(support_labels, num_classes).to(s_p.dtype) - prior_seen

    k_ss = (s_p @ s_p.T).sub_(1.0).mul_(beta).exp_()
    k_ss.diagonal().add_(reg_krr)
    coef = _spd_solve_inplace(k_ss, rhs)
    del k_ss

    sim_xs = x_p @ s_p.T
    k_xs = torch.exp(-beta * (1.0 - sim_xs))
    krr_raw = k_xs @ coef

    # 3. Positive-only gating (automatically disabled at 100% class coverage)
    used_beta_g = beta
    if bool(covered.all()) or gate_mode == "none":
        krr_out = krr_raw
    else:
        if gate_mode == "adaptive":
            used_beta_g = estimate_adaptive_beta_g(
                s_p, support_labels, c_val=c_val, q_other=q_other,
                beta_min=beta_g_min, beta_max=beta_g_max,
            )
            k_gate = torch.exp(-used_beta_g * (1.0 - sim_xs))
        elif gate_mode == "shared":
            k_gate = k_xs
        else:
            raise ValueError(f"Unknown gate_mode: {gate_mode!r}")

        idx_exp = support_labels[None, :].expand(len(query), -1)
        cls_aff = torch.zeros(len(query), num_classes, device=support_keys.device, dtype=k_gate.dtype)
        cls_aff.scatter_reduce_(1, idx_exp, k_gate, reduce="amax", include_self=True)
        cls_aff = cls_aff.pow(gate_power)
        krr_out = torch.where(krr_raw > 0, krr_raw * cls_aff, krr_raw)

    # 4. Conservative candidate ordering
    if zero_val:
        cands = [base_logits + fixed_w_0val * krr_out]
    else:
        cands = [base_logits + w * krr_out for w in WEIGHT_GRID]
        if clip_fallback:
            cands = [zs_cupl] + cands

    if return_meta:
        return cands, {"beta": float(beta), "beta_g": float(used_beta_g)}
    return cands


def select_conservative(
    cands: list[torch.Tensor],
    n_val: int,
    val_labels: torch.Tensor,
    val_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Select the first candidate index maximizing seen-validation Top-1."""
    if val_mask is not None:
        vy = val_labels[val_mask]
        hits = [int(c[:n_val][val_mask].argmax(dim=1).eq(vy).sum()) for c in cands]
    else:
        hits = [int(c[:n_val].argmax(dim=1).eq(val_labels).sum()) for c in cands]
    best_idx = max(range(len(hits)), key=hits.__getitem__)
    return cands[best_idx][n_val:], best_idx


def evaluate_partial_coverage(
    test_logits: torch.Tensor,
    test_labels: torch.Tensor,
    covered: torch.Tensor,
    clip_pred: torch.Tensor,
) -> dict[str, float]:
    """Compute seen accuracy, unseen accuracy, harmonic mean H, and hijacking rate."""
    pred = test_logits.argmax(dim=1)
    correct = pred.eq(test_labels)
    clip_correct = clip_pred.eq(test_labels)
    is_seen = covered[test_labels]
    is_unseen = ~is_seen

    seen_acc = 100.0 * float((correct & is_seen).sum()) / max(1, int(is_seen.sum()))
    unseen_acc = 100.0 * float((correct & is_unseen).sum()) / max(1, int(is_unseen.sum()))
    h_mean = (2.0 * seen_acc * unseen_acc / (seen_acc + unseen_acc)) if (seen_acc + unseen_acc) > 0 else 0.0

    unseen_clip_ok = clip_correct & is_unseen
    n_ok = int(unseen_clip_ok.sum())
    hijacked_pct = (
        100.0 * float((unseen_clip_ok & ~correct & covered[pred]).sum()) / n_ok
        if n_ok > 0 else float("nan")
    )
    return {
        "seen_acc": seen_acc,
        "unseen_acc": unseen_acc,
        "H": h_mean,
        "hijacked_pct": hijacked_pct,
    }
