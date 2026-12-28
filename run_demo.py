"""Minimal runnable demo for Pure-CSK.

Examples:
    python run_demo.py
    python run_demo.py --mode cache --cache /path/to/eurosat.safetensors --seen-ratio 0.25 --shots 4
"""
from __future__ import annotations

import argparse
import numpy as np
import torch
from torch.nn.functional import normalize

from pure_csk import (
    IGT_TEMPERATURES,
    build_pure_csk_candidates,
    compute_igt_prototypes,
    evaluate_partial_coverage,
    select_conservative,
)


def make_synthetic_episode(
    num_classes: int = 40,
    dim: int = 512,
    seen_classes: int = 10,
    shots: int = 4,
    val_per_class: int = 4,
    test_per_class: int = 30,
    num_prompts: int = 6,
    seed: int = 0,
    device: str = "cpu",
):
    """Create a synthetic partial-coverage CLIP-like embedding episode."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    shared_dir = normalize(torch.randn(1, dim, generator=g), dim=1)
    class_centers = normalize(0.80 * shared_dir + 0.20 * torch.randn(num_classes, dim, generator=g), dim=1)
    # Prompts are noisy text proxies aligned with class centers
    prompts = normalize(
        class_centers[:, None, :] + 0.14 * torch.randn(num_classes, num_prompts, dim, generator=g),
        dim=2,
    )
    prompt_mask = torch.ones(num_classes, num_prompts, dtype=torch.bool)

    seen_ids = torch.arange(seen_classes)
    covered = torch.zeros(num_classes, dtype=torch.bool)
    covered[seen_ids] = True

    sup_f = torch.cat([
        normalize(class_centers[c : c + 1] + 0.09 * torch.randn(shots, dim, generator=g), dim=1)
        for c in seen_ids
    ])
    sup_y = torch.repeat_interleave(seen_ids, shots)

    val_f = torch.cat([
        normalize(class_centers[c : c + 1] + 0.09 * torch.randn(val_per_class, dim, generator=g), dim=1)
        for c in seen_ids
    ])
    val_y = torch.repeat_interleave(seen_ids, val_per_class)

    test_f = torch.cat([
        normalize(class_centers[c : c + 1] + 0.10 * torch.randn(test_per_class, dim, generator=g), dim=1)
        for c in range(num_classes)
    ])
    test_y = torch.repeat_interleave(torch.arange(num_classes), test_per_class)

    return (
        sup_f.to(device), sup_y.to(device),
        val_f.to(device), val_y.to(device),
        test_f.to(device), test_y.to(device),
        prompts.to(device), prompt_mask.to(device),
        covered.to(device), float(shots), 50.0,
    )


def load_cache_episode(cache_path: str, seen_ratio: float, shots: int, seed: int, device: str):
    """Load one partial-coverage episode from a safetensors CLIP feature cache."""
    from safetensors.torch import load_file

    blob = load_file(cache_path)
    pm = blob["prompt_mask"].bool().to(device)
    prompts = (normalize(blob["prompts"].float(), dim=2) * blob["prompt_mask"][:, :, None].float()).to(device)
    vt_f, vt_y = blob["val_tune_features"].float().to(device), blob["val_tune_labels"].long().to(device)
    te_f, te_y = blob["test_features"].float().to(device), blob["test_labels"].long().to(device)
    pool10, pool_y = blob["pool_10views"].float().to(device), blob["pool_labels"].long().to(device)
    seed_idx = blob["seed_pool_indices"]  # [num_seeds, C, 16]

    num_classes = prompts.shape[0]
    n_seen = max(2, min(num_classes - 1, int(round(num_classes * seen_ratio))))
    order = np.random.default_rng(seed).permutation(num_classes)[:n_seen]
    idx_t = torch.cat([seed_idx[seed % seed_idx.shape[0], c, :shots] for c in order]).to(device)

    sup_f = normalize(pool10[idx_t].mean(dim=1), dim=1)
    sup_y = pool_y[idx_t]
    covered = torch.zeros(num_classes, dtype=torch.bool, device=device)
    covered[torch.as_tensor(order, device=device)] = True

    seen_mask = torch.zeros(len(vt_y), dtype=torch.bool, device=device)
    for c in order:
        hits = torch.where(vt_y == int(c))[0][:min(shots, 4)]
        seen_mask[hits] = True
    val_f, val_y = vt_f[seen_mask], vt_y[seen_mask]

    ds_name = cache_path.replace("\\", "/").split("/")[-1].replace(".safetensors", "").lower()
    gamma_igt = IGT_TEMPERATURES.get(ds_name, 50.0)
    return sup_f, sup_y, val_f, val_y, te_f, te_y, prompts, pm, covered, float(shots), gamma_igt


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Run Pure-CSK partial-coverage adaptation demo.")
    parser.add_argument("--mode", choices=("synthetic", "cache"), default="synthetic")
    parser.add_argument("--cache", type=str, default=None, help="Path to .safetensors CLIP cache (--mode cache).")
    parser.add_argument("--seen-ratio", type=float, default=0.25, help="Fraction of seen classes in cache mode.")
    parser.add_argument("--shots", type=int, default=4, help="Shots per seen class.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.mode == "synthetic":
        data = make_synthetic_episode(shots=args.shots, seed=args.seed, device=device)
    else:
        if not args.cache:
            raise ValueError("--cache is required when --mode cache.")
        data = load_cache_episode(args.cache, args.seen_ratio, args.shots, args.seed, device)

    sup_f, sup_y, val_f, val_y, test_f, test_y, prompts, pm, covered, shots_eff, gamma_igt = data
    n_val = len(val_f)
    query = torch.cat((val_f, test_f), dim=0)
    text_cupl = normalize(prompts.sum(dim=1) / pm.sum(dim=1, keepdim=True).float(), dim=1)
    zs_cupl = query @ text_cupl.T
    clip_pred = zs_cupl[n_val:].argmax(dim=1)
    igt = compute_igt_prototypes(sup_f, sup_y, prompts, pm, covered, gamma_igt=gamma_igt)

    print(f"Device: {device} | C={prompts.shape[0]} | seen={int(covered.sum())} | shots={shots_eff:.0f}")
    print(f"{'Variant':<26} {'Seen':>7} {'Unseen':>7} {'H':>7} {'Hijack':>8} {'Idx':>5} {'beta_g':>7}")
    print("-" * 74)

    zs_m = evaluate_partial_coverage(zs_cupl[n_val:], test_y, covered, clip_pred)
    print(f"{'Zero-shot CLIP-CuPL':<26} {zs_m['seen_acc']:>7.2f} {zs_m['unseen_acc']:>7.2f} {zs_m['H']:>7.2f} {zs_m['hijacked_pct']:>7.2f}% {'--':>5} {'--':>7}")

    for label, gmode, fb in [
        ("Ungated (seen-val)", "none", False),
        ("Shared gate (seen-val)", "shared", False),
        ("Pure-CSK (no fallback)", "adaptive", False),
        ("Pure-CSK (+fallback)", "adaptive", True),
    ]:
        cands, meta = build_pure_csk_candidates(
            query, sup_f, sup_y, igt, zs_cupl, covered, shots_eff,
            gate_mode=gmode, clip_fallback=fb, return_meta=True,
        )
        logits_te, best_i = select_conservative(cands, n_val, val_y)
        m = evaluate_partial_coverage(logits_te, test_y, covered, clip_pred)
        print(f"{label:<26} {m['seen_acc']:>7.2f} {m['unseen_acc']:>7.2f} {m['H']:>7.2f} {m['hijacked_pct']:>7.2f}% {best_i:>5} {meta['beta_g']:>7.1f}")


if __name__ == "__main__":
    main()
