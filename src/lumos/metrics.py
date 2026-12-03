"""The paper's metrics, on spectra in counts/s."""

import numpy as np
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import pearsonr, wasserstein_distance
from skimage.metrics import peak_signal_noise_ratio
from sklearn.metrics import auc, mean_squared_error


def psnr(gt, pred):
    """PSNR with the reference's maximum as the peak."""
    return float(peak_signal_noise_ratio(gt, pred, data_range=np.max(gt)))


def scale_invariant_psnr(gt, pred):
    """PSNR after removing both means and fitting the prediction's scale to the reference (in units of its
    std)."""
    gt_std = np.std(gt) + 1e-10
    peak = (np.max(gt) - np.min(gt)) / gt_std
    g = (gt - np.mean(gt)) / gt_std
    p = pred - np.mean(pred)
    # Least-squares scalar projection of centred pred onto standardised gt.
    p = p * np.sum((g - np.mean(g)) * p) / (np.sum(p * p) + 1e-10)
    mse = mean_squared_error(g, p)
    return float("inf") if mse == 0 else float(10 * np.log10(peak**2 / mse))


def pearson_r(gt, pred):
    return float(pearsonr(gt.ravel(), pred.ravel())[0])


def spectral_angle_mapper(gt, pred):
    """Angle between the spectra as vectors, in degrees."""
    a = gt / (np.linalg.norm(gt) + 1e-10)
    b = pred / (np.linalg.norm(pred) + 1e-10)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def wasserstein_dist(gt, pred, wn):
    """Earth mover's distance in cm^-1 between the spectra as distributions (negative values clipped)."""
    g, p = np.clip(gt, 0, None), np.clip(pred, 0, None)
    return float(wasserstein_distance(wn, wn, u_weights=g / (g.sum() + 1e-10), v_weights=p / (p.sum() + 1e-10)))


def optimise_savgol_window(inputs, gts, baseline_fn, windows, orders, n_samples, rng):
    """Savitzky-Golay window and order maximising mean PSNR of the baseline-corrected spectra, on n_samples of
    the spectra drawn with rng. Returns (window, order)."""
    idx = rng.choice(len(inputs), min(n_samples, len(inputs)), replace=False)
    best, best_cost = (windows[0], orders[0]), np.inf
    for order in orders:
        for w in windows:
            if w <= order:
                continue
            costs = []
            for x, gt in zip(inputs[idx], gts[idx], strict=True):
                try:
                    smooth = savgol_filter(x.astype(np.float64), w, order)
                    v = psnr(gt, smooth - baseline_fn(smooth)[0])
                    costs.append(-v if np.isfinite(v) else np.inf)
                except Exception:  # a baseline fit that fails on one spectrum is skipped
                    pass
            if costs and np.mean(costs) < best_cost:
                best, best_cost = (w, order), float(np.mean(costs))
    return best


def _pr_curve(gt_peaks, pred_peaks, n_gt, wn, match_cm):
    """Precision and recall over predicted peaks ranked by confidence, each matched greedily to the nearest
    unmatched reference peak within match_cm. Returns precisions, recalls, matched pairs and their errors."""
    unmatched = {i: list(p) for i, p in gt_peaks.items()}
    hits, pairs, errors = [], [], []
    for i, p, _ in sorted(pred_peaks, key=lambda x: x[2], reverse=True):
        close = [(g, abs(wn[g] - wn[p])) for g in unmatched.get(i, []) if abs(wn[g] - wn[p]) <= match_cm]
        if close:
            g, d = min(close, key=lambda x: x[1])
            unmatched[i].remove(g)
            hits.append(1)
            pairs.append((i, g, p))
            errors.append(d)
        else:
            hits.append(0)
    tp = np.cumsum(hits)
    fp = np.cumsum(1 - np.asarray(hits))
    precisions = np.concatenate(([1.0], np.divide(tp, tp + fp, out=np.ones(len(tp)), where=(tp + fp) > 0)))
    recalls = np.concatenate(([0.0], tp / n_gt))
    return precisions, recalls, pairs, errors


def dataset_peak_metrics(gts, preds, wn, prominence, distance, match_cm=5.0, curve=False):
    """Peak metrics pooled over spectra [N, W]: AUPRC, maximum F1, mean position error (cm^-1) and mean height
    error (counts/s) of the matched peaks.

    Reference peaks have at least the given prominence. Predicted peaks are ranked by prominence and capped per
    spectrum at the mean number of reference peaks. With curve, also the precision, recall and F1 arrays.
    """
    gt_peaks = {i: find_peaks(g, prominence=prominence, distance=distance)[0] for i, g in enumerate(gts)}
    top_k = max(1, int(round(np.mean([len(p) for p in gt_peaks.values()]))))
    pred_peaks = []
    for i, pred in enumerate(preds):
        # prominence=0.0 returns every local maximum with its prominence for top-k ranking.
        pk, props = find_peaks(pred, prominence=0.0, distance=distance)
        keep = np.argsort(props["prominences"])[-top_k:]
        pred_peaks += [(i, int(p), float(c)) for p, c in zip(pk[keep], props["prominences"][keep], strict=True)]
    n_gt = sum(len(p) for p in gt_peaks.values())
    if n_gt == 0 or not pred_peaks:
        out = dict(ap=0.0, max_f1=0.0, mean_shift=np.nan, height_err=np.nan)
        return out | (dict(precisions=np.array([1.0]), recalls=np.array([0.0]), f1s=np.array([0.0])) if curve else {})

    precisions, recalls, pairs, errors = _pr_curve(gt_peaks, pred_peaks, n_gt, wn, match_cm)
    f1s = np.zeros_like(precisions)
    ok = (precisions + recalls) > 0
    f1s[ok] = 2 * precisions[ok] * recalls[ok] / (precisions[ok] + recalls[ok])
    heights = [abs(float(gts[i][g]) - float(preds[i][p])) for i, g, p in pairs]
    out = dict(
        ap=float(auc(recalls, precisions)),
        max_f1=float(f1s.max()),
        mean_shift=float(np.mean(errors)) if errors else np.nan,
        height_err=float(np.mean(heights)) if heights else np.nan,
    )
    return out | (dict(precisions=precisions, recalls=recalls, f1s=f1s) if curve else {})
