"""
Standard saliency-evaluation metrics (MIT/Tuebingen saliency benchmark definitions).

Conventions
-----------
sal  : predicted saliency map, 2-D float array (any range)
fix  : binary fixation map (1 where an observer fixated), same shape as `sal`
dens : continuous ground-truth fixation-density map (blurred fixations), same shape

Location-based metrics (need fixation points): AUC_Judd, AUC_Borji, sAUC, NSS, InfoGain
Distribution-based metrics (need density maps): CC, KLD, SIM
"""
import numpy as np

EPS = np.finfo(np.float64).eps


def _normalize(x):
    x = np.asarray(x, dtype=np.float64)
    rng = x.max() - x.min()
    return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)


def _as_distribution(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.min()
    s = x.sum()
    return x / s if s > 0 else np.full_like(x, 1.0 / x.size)


def AUC_Judd(sal, fix):
    """ROC area: thresholds at every fixated saliency value (Judd et al., 2009)."""
    fix = np.asarray(fix) > 0
    if not fix.any():
        return np.nan
    s = _normalize(sal).ravel()
    f = fix.ravel()
    s_fix = np.sort(s[f])[::-1]
    n_fix, n_pix = len(s_fix), len(s)
    s_sorted = np.sort(s)
    above = n_pix - np.searchsorted(s_sorted, s_fix, side="left")        # pixels with saliency >= threshold
    tp = np.concatenate([[0], np.arange(1, n_fix + 1) / n_fix, [1]])
    fp = np.concatenate([[0], (above - np.arange(1, n_fix + 1)) / (n_pix - n_fix), [1]])
    return float(np.trapz(tp, fp)) if hasattr(np, "trapz") else float(np.trapezoid(tp, fp))


def _auc_with_negatives(s_pos, s_neg, n_thresh=100):
    thresholds = np.linspace(0, 1, n_thresh)[::-1]
    tp = np.array([(s_pos >= t).mean() for t in thresholds])
    fp = np.array([(s_neg >= t).mean() for t in thresholds])
    tp, fp = np.concatenate([[0], tp, [1]]), np.concatenate([[0], fp, [1]])
    return float(np.sum(np.diff(fp) * (tp[1:] + tp[:-1]) / 2))


def AUC_Borji(sal, fix, n_splits=100, seed=0):
    """ROC area with negatives sampled uniformly from the image (Borji et al., 2013)."""
    fix = np.asarray(fix) > 0
    if not fix.any():
        return np.nan
    rng = np.random.default_rng(seed)
    s = _normalize(sal).ravel()
    s_pos = s[fix.ravel()]
    aucs = [_auc_with_negatives(s_pos, s[rng.integers(0, s.size, len(s_pos))]) for _ in range(n_splits)]
    return float(np.mean(aucs))


def sAUC(sal, fix, other_fix, n_splits=20, seed=0):
    """Shuffled AUC: negatives are fixations from *other* images, which removes the centre-bias advantage."""
    fix = np.asarray(fix) > 0
    other = np.asarray(other_fix) > 0
    if not fix.any() or not other.any():
        return np.nan
    rng = np.random.default_rng(seed)
    s = _normalize(sal)
    s_pos = s[fix]
    neg_pool = s[other & ~fix]
    if len(neg_pool) == 0:
        return np.nan
    aucs = [_auc_with_negatives(s_pos, rng.choice(neg_pool, len(s_pos))) for _ in range(n_splits)]
    return float(np.mean(aucs))


def NSS(sal, fix):
    """Normalised scanpath saliency: mean z-scored saliency at fixated pixels."""
    fix = np.asarray(fix) > 0
    if not fix.any():
        return np.nan
    s = np.asarray(sal, dtype=np.float64)
    sd = s.std()
    return float(((s - s.mean()) / sd)[fix].mean()) if sd > 0 else 0.0


def CC(sal, dens):
    """Pearson linear correlation between prediction and ground-truth density."""
    a, b = np.asarray(sal, np.float64).ravel(), np.asarray(dens, np.float64).ravel()
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def KLD(sal, dens):
    """KL divergence of the prediction from the ground-truth distribution (lower is better)."""
    p, q = _as_distribution(dens), _as_distribution(sal)
    return float(np.sum(p * np.log(EPS + p / (q + EPS))))


def SIM(sal, dens):
    """Similarity: sum of the pixel-wise minimum of the two distributions (histogram intersection)."""
    return float(np.minimum(_as_distribution(sal), _as_distribution(dens)).sum())


def InfoGain(sal, fix, baseline):
    """Information gain over a baseline model (e.g. centre bias), in bits per fixation."""
    fix = np.asarray(fix) > 0
    if not fix.any():
        return np.nan
    p, b = _as_distribution(sal), _as_distribution(baseline)
    return float(np.mean(np.log2(EPS + p[fix]) - np.log2(EPS + b[fix])))


ALL = {"AUC_Judd": AUC_Judd, "AUC_Borji": AUC_Borji, "NSS": NSS, "CC": CC, "KLD": KLD, "SIM": SIM}
