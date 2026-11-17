"""ROC metrics at low false-positive rates, with bootstrap intervals over people.

TPR at a fixed FPR is computed the conservative way: the threshold is set so
that at most floor(alpha * negatives) non-members score strictly above it, and
only members strictly above it count as true positives. Ties never help the
attack. With 3,000 held-out people, 0.1% FPR allows 3 false positives, so
that number is reported next to every TPR at 0.1%.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability a random member outscores a random non-member, ties counted half (Mann-Whitney)."""
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def tpr_at_fpr(pos: np.ndarray, neg: np.ndarray, alpha: float) -> float:
    k = math.floor(alpha * len(neg) + 1e-9)  # false positives allowed
    if k >= len(neg):
        return 1.0
    thr = np.sort(neg)[::-1][k]  # the (k+1)-th highest non-member score; strictly above it are <= k negatives
    return float((pos > thr).mean())


def roc_points(pos: np.ndarray, neg: np.ndarray, n: int = 200) -> dict[str, list[float]]:
    """A log-spaced sample of the ROC curve, for plotting on log axes."""
    fprs = np.unique(np.concatenate([np.geomspace(1 / len(neg), 1, n), [1.0]]))
    return {"fpr": fprs.round(6).tolist(), "tpr": [round(tpr_at_fpr(pos, neg, a), 6) for a in fprs]}


def summarise(scores: dict[str, float], members: set[str], nonmembers: set[str], boot: int = 1000,
              seed: int = 0, alphas: tuple[float, ...] = (0.01, 0.001)) -> dict:
    """AUROC and TPR at each FPR, with 95% intervals from resampling people (members and non-members
    separately, so each resample keeps the same counts)."""
    pos = np.array([scores[p] for p in sorted(members) if p in scores])
    neg = np.array([scores[p] for p in sorted(nonmembers) if p in scores])
    out = {"members": len(pos), "nonmembers": len(neg), "auroc": auroc(pos, neg)}
    for a in alphas:
        out[f"tpr@{a:g}"] = tpr_at_fpr(pos, neg, a)
        out[f"fp_allowed@{a:g}"] = math.floor(a * len(neg) + 1e-9)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in ["auroc", *(f"tpr@{a:g}" for a in alphas)]}
    for _ in range(boot):
        p = pos[rng.integers(0, len(pos), len(pos))]
        n = neg[rng.integers(0, len(neg), len(neg))]
        draws["auroc"].append(auroc(p, n))
        for a in alphas:
            draws[f"tpr@{a:g}"].append(tpr_at_fpr(p, n, a))
    for k, v in draws.items():
        out[f"{k}_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out["roc"] = roc_points(pos, neg)
    return out
