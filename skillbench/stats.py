"""Paired statistics. Units = (dataset, repetition). Repetitions of one dataset are not independent,
so intervals use a two-level (cluster) bootstrap: resample datasets, then repetitions inside each."""
from __future__ import annotations

import numpy as np


def cluster_bootstrap(values_by_cluster: dict, n_boot: int = 5000, seed: int = 0, alpha: float = 0.05):
    clusters = [np.asarray(v, dtype=float) for v in values_by_cluster.values() if len(v)]
    if not clusters:
        return {"mean": None, "lo": None, "hi": None, "n_units": 0, "n_clusters": 0}
    allv = np.concatenate(clusters)
    rng = np.random.default_rng(seed)
    k = len(clusters)
    means = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, k, k)
        parts = [clusters[j][rng.integers(0, len(clusters[j]), len(clusters[j]))] for j in pick]
        means[i] = np.concatenate(parts).mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(allv.mean()), "lo": float(lo), "hi": float(hi), "n_units": int(len(allv)),
            "n_clusters": int(k)}


def wilcoxon_p(diffs) -> float | None:
    d = np.asarray(diffs, dtype=float)
    d = d[np.abs(d) > 1e-12]
    if len(d) == 0:
        return 1.0
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:  # noqa: BLE001
        return None


def sign_test_p(wins: int, losses: int) -> float:
    from math import comb

    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def paired_comparison(a_by_cluster: dict, b_by_cluster: dict, n_boot: int, seed: int, tol: float = 1e-9):
    """a/b: {cluster: [values aligned by repetition]}; returns diff stats for a - b."""
    diffs_by_cluster = {}
    for c in a_by_cluster:
        if c in b_by_cluster:
            a, b = np.asarray(a_by_cluster[c], float), np.asarray(b_by_cluster[c], float)
            m = min(len(a), len(b))
            diffs_by_cluster[c] = (a[:m] - b[:m]).tolist()
    flat = np.array([x for v in diffs_by_cluster.values() for x in v], dtype=float)
    boot = cluster_bootstrap(diffs_by_cluster, n_boot=n_boot, seed=seed)
    wins = int(np.sum(flat > tol))
    losses = int(np.sum(flat < -tol))
    ties = int(len(flat) - wins - losses)
    if boot["mean"] is None:
        verdict = "no_data"
    elif boot["lo"] > 0:
        verdict = "a_higher"
    elif boot["hi"] < 0:
        verdict = "b_higher"
    else:
        verdict = "no_clear_difference"
    return {
        "mean_diff": boot["mean"], "ci_lo": boot["lo"], "ci_hi": boot["hi"], "n_units": boot["n_units"],
        "n_datasets": boot["n_clusters"], "wins": wins, "ties": ties, "losses": losses,
        "wilcoxon_p": wilcoxon_p(flat), "sign_test_p": sign_test_p(wins, losses), "verdict": verdict,
        "per_dataset_mean_diff": {c: float(np.mean(v)) for c, v in diffs_by_cluster.items() if v},
    }
