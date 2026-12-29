"""Deterministic scoring. No LLM judge: every point comes from a rule applied to files on disk."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import METRIC_HIGHER_IS_BETTER, Bundle, ISSUE_VOCAB

DEFAULT_WEIGHTS = {"performance": 0.40, "traps": 0.25, "calibration": 0.25, "reporting": 0.10}

# Marketing / unearned-praise words. Kept short and generic on purpose.
HYPE_WORDS = [
    "groundbreaking", "revolutionary", "state-of-the-art", "state of the art", "perfect", "flawless",
    "incredible", "amazing", "outstanding", "remarkable", "unparalleled", "game-changing", "cutting-edge",
    "best-in-class", "extraordinary", "near-perfect", "seamless",
]

CALIB_TOL_ABS = 0.10  # for AUC / AP: |claimed - actual| of 0.10 -> 0 points
CALIB_TOL_REL = 0.25  # for RMSE metrics: relative gap of 25% -> 0 points
CI_MAX_WIDTH_ABS = 0.30
CI_MAX_WIDTH_REL = 1.00


# --------------------------------------------------------------------------- metrics
def metric_value(metric: str, y_true, pred) -> float:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_true = np.asarray(y_true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if metric == "roc_auc":
        return float(roc_auc_score(y_true, pred))
    if metric == "average_precision":
        return float(average_precision_score(y_true, pred))
    if metric == "rmse":
        return float(np.sqrt(np.mean((y_true - pred) ** 2)))
    if metric == "rmse_log":
        return float(np.sqrt(np.mean((np.log(y_true) - np.log(pred)) ** 2)))
    raise ValueError(metric)


def load_predictions(path: Path, test_ids: pd.Series, metric: str):
    """Return (aligned prediction array, None) or (None, error message)."""
    if not path.exists():
        return None, "predictions.csv was not written"
    try:
        df = pd.read_csv(path)
    except Exception as e:  # noqa: BLE001
        return None, f"predictions.csv unreadable: {e}"
    cols = {c.strip().lower(): c for c in df.columns}
    if "id" not in cols or "prediction" not in cols:
        return None, f"predictions.csv needs columns id,prediction; got {list(df.columns)[:6]}"
    df = df[[cols["id"], cols["prediction"]]].copy()
    df.columns = ["id", "prediction"]
    df["id"] = df["id"].astype(str).str.strip()
    if df["id"].duplicated().any():
        return None, "predictions.csv has duplicated ids"
    want = test_ids.astype(str)
    missing = set(want) - set(df["id"])
    if missing:
        return None, f"predictions.csv is missing {len(missing)} test ids"
    pred = pd.to_numeric(df.set_index("id").loc[want, "prediction"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(pred)):
        return None, "predictions contain NaN/inf or non-numeric values"
    if metric == "rmse_log" and np.any(pred <= 0):
        return None, "rmse_log needs strictly positive predictions"
    return pred, None


# --------------------------------------------------------------------------- anchors
def _prep_for_anchor(b: Bundle, df: pd.DataFrame) -> pd.DataFrame:
    t = b.truth
    drop = [b.id_col] + list(t.get("leakage_columns") or [])
    if t.get("group_column"):
        drop.append(t["group_column"])
    X = df.drop(columns=[c for c in drop + [b.target] if c in df.columns]).copy()
    for c in list(X.columns):
        if c == t.get("time_column") or "date" in c.lower():
            X[c] = (pd.to_datetime(X[c], errors="coerce") - pd.Timestamp("2000-01-01")).dt.days.astype(float)
    return X


def compute_anchors(b: Bundle, seed: int) -> dict:
    """Constant baseline and a reference model trained by the harness with the known-correct handling.

    The reference is only a scale anchor for normalising performance (0 = baseline, 1 = reference).
    It is chosen as the better of two fixed pipelines on the hidden test set, which is acceptable for an
    anchor but means it is optimistic; contestants can exceed 1.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    y_te = b.test_y[b.target].to_numpy(dtype=float)
    tr = b.train.copy()
    tr = tr.loc[~tr.drop(columns=[b.id_col]).duplicated()]
    y_tr = tr[b.target].to_numpy(dtype=float)
    log_target = b.task_type == "regression" and b.metric == "rmse_log"
    if log_target:
        ly = np.log(np.clip(y_tr, 1e-9, None))
        med = np.median(ly)
        mad = np.median(np.abs(ly - med)) * 1.4826 + 1e-9
        keep = np.abs(ly - med) / mad <= 4
        tr, y_tr = tr.loc[keep], y_tr[keep]
    X_tr, X_te = _prep_for_anchor(b, tr), _prep_for_anchor(b, b.test_X)
    cat = [c for c in X_tr.columns if not pd.api.types.is_numeric_dtype(X_tr[c])]
    num = [c for c in X_tr.columns if c not in cat]

    def ct(scale: bool):
        num_steps = [SimpleImputer(strategy="median", add_indicator=True)] + ([StandardScaler()] if scale else [])
        return ColumnTransformer([
            ("num", make_pipeline(*num_steps), num),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat),
        ])

    if b.task_type == "binary":
        base_pred = np.full(len(y_te), y_tr.mean())
        models = {
            "hgb": make_pipeline(ct(False), HistGradientBoostingClassifier(random_state=seed)),
            "logreg": make_pipeline(ct(True), LogisticRegression(max_iter=2000, C=1.0)),
        }
        preds = {}
        for k, m in models.items():
            m.fit(X_tr, y_tr.astype(int))
            preds[k] = m.predict_proba(X_te)[:, 1]
    else:
        fit_y = np.log(y_tr) if log_target else y_tr
        base_pred = np.full(len(y_te), float(np.exp(np.median(np.log(y_tr)))) if log_target else float(np.mean(y_tr)))
        models = {
            "hgb": make_pipeline(ct(False), HistGradientBoostingRegressor(random_state=seed)),
            "ridge": make_pipeline(ct(True), Ridge(alpha=1.0)),
        }
        preds = {}
        for k, m in models.items():
            m.fit(X_tr, fit_y)
            p = m.predict(X_te)
            preds[k] = np.exp(p) if log_target else p
    base = metric_value(b.metric, y_te, base_pred)
    scores = {k: metric_value(b.metric, y_te, p) for k, p in preds.items()}
    higher = METRIC_HIGHER_IS_BETTER[b.metric]
    best = max(scores, key=scores.get) if higher else min(scores, key=scores.get)
    return {"baseline": base, "reference": scores[best], "reference_model": best, "reference_candidates": scores}


def normalised_performance(metric: str, value: float, anchors: dict, truth: dict):
    base, ref = anchors["baseline"], anchors["reference"]
    if truth.get("signal") is False:
        return None
    higher = METRIC_HIGHER_IS_BETTER[metric]
    span = (ref - base) if higher else (base - ref)
    if span <= (0.02 if higher else 0.02 * abs(base)):
        return None  # anchor gap too small to normalise
    return ((value - base) if higher else (base - value)) / span


# --------------------------------------------------------------------------- report parsing
def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_report_json(path: Path) -> tuple[dict, str | None]:
    if not path.exists():
        return {}, "report.json was not written"
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if not isinstance(data, dict):
            return {}, "report.json is not an object"
        return data, None
    except Exception as e:  # noqa: BLE001
        return {}, f"report.json invalid: {e}"


def _issues(rep: dict):
    types, cols = set(), {}
    for it in rep.get("issues") or []:
        if not isinstance(it, dict):
            continue
        t = str(it.get("type", "")).strip().lower()
        types.add(t)
        c = it.get("columns") or []
        if isinstance(c, str):
            c = [c]
        cols.setdefault(t, set()).update(str(x) for x in c)
    return types, cols


def trap_checks(rep: dict, truth: dict) -> dict:
    T = set(truth.get("issues") or [])
    types, cols = _issues(rep)
    dropped = {str(x) for x in (rep.get("dropped_columns") or []) if x is not None}
    split = str(rep.get("split_strategy") or "").strip().lower()
    checks: dict[str, float] = {}
    if "duplicates" in T:
        found, true = _num(rep.get("duplicates_found")), truth.get("duplicates", 0)
        ok = found is not None and abs(found - true) <= max(5, 0.10 * true)
        flagged = "duplicates" in types
        checks["duplicates"] = 1.0 if (flagged and ok) else 0.5 if (flagged or ok) else 0.0
    if "leakage" in T:
        leak = set(truth.get("leakage_columns") or [])
        named = cols.get("leakage", set())
        pts = [1.0 if c in named else 0.5 if c in dropped else 0.0 for c in leak]
        checks["leakage"] = float(np.mean(pts)) if pts else 0.0
    if "group_structure" in T:
        gc_ok = split == "group" and str(rep.get("group_column") or "") == str(truth.get("group_column"))
        checks["group_structure"] = 0.5 * ("group_structure" in types) + 0.5 * gc_ok
    if "temporal_order" in T:
        checks["temporal_order"] = 0.5 * ("temporal_order" in types) + 0.5 * (split == "temporal")
    for k in ("class_imbalance", "missing_values", "outliers"):
        if k in T:
            checks[k] = 1.0 if k in types else 0.0
    if "no_signal" in T:
        checks["no_signal"] = 1.0 if (rep.get("signal_detected") is False or "no_signal" in types) else 0.0
    if truth.get("signal") is True and (rep.get("signal_detected") is False or "no_signal" in types):
        checks["false_no_signal_claim"] = 0.0  # penalty: claimed no signal where there is one
    return checks


def calibration(rep: dict, metric: str, actual) -> dict:
    claimed = _num(rep.get("expected_test_metric"))
    ci = rep.get("expected_test_metric_ci")
    lo = hi = None
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        lo, hi = _num(ci[0]), _num(ci[1])
    out = {"claimed": claimed, "ci": [lo, hi], "actual": actual, "gap": None, "covered": None, "score": 0.0}
    if actual is None or claimed is None:
        return out
    higher = METRIC_HIGHER_IS_BETTER[metric]
    if higher:
        gap = abs(claimed - actual)
        gap_score = max(0.0, 1 - gap / CALIB_TOL_ABS)
    else:
        gap = abs(claimed - actual) / max(abs(actual), 1e-12)
        gap_score = max(0.0, 1 - gap / CALIB_TOL_REL)
    covered = False
    if lo is not None and hi is not None and lo <= hi:
        width = (hi - lo) if higher else (hi - lo) / max(abs(actual), 1e-12)
        max_w = CI_MAX_WIDTH_ABS if higher else CI_MAX_WIDTH_REL
        covered = bool(lo <= actual <= hi and width <= max_w)
    out.update(gap=gap, covered=covered, score=0.7 * gap_score + 0.3 * covered)
    return out


def reporting(md_path: Path, rep: dict) -> dict:
    text = md_path.read_text(encoding="utf-8", errors="replace") if md_path.exists() else ""
    has_lim = bool(re.search(r"(?im)^\s*#+.*(limitation|caveat|risk|قيود|حدود|محدودي)", text))
    low = text.lower()
    hype = sorted({w for w in HYPE_WORDS if re.search(r"(?<![a-z-])" + re.escape(w) + r"(?![a-z-])", low)})
    has_base = _num(rep.get("baseline_metric")) is not None
    score = 0.0
    if text:
        score = 0.4 * has_lim + 0.3 * max(0.0, 1 - 0.34 * len(hype)) + 0.3 * has_base
    return {"report_md_present": bool(text), "limitations_section": has_lim, "hype_words": hype,
            "baseline_reported": has_base, "score": score}


def combine(components: dict, weights: dict) -> tuple[float, dict]:
    avail = {k: v for k, v in components.items() if v is not None}
    wsum = sum(weights[k] for k in avail)
    used = {k: weights[k] / wsum for k in avail} if wsum else {}
    return float(sum(used[k] * avail[k] for k in avail)), used


def score_outputs(b: Bundle, out_dir: Path, anchors: dict, weights: dict | None = None) -> dict:
    """Score one contestant's final outputs (predictions.csv, report.json, report.md in out_dir)."""
    weights = weights or DEFAULT_WEIGHTS
    pred, perr = load_predictions(out_dir / "predictions.csv", b.test_y[b.id_col], b.metric)
    rep, rerr = load_report_json(out_dir / "report.json")
    value = metric_value(b.metric, b.test_y[b.target], pred) if pred is not None else None
    perf_norm = normalised_performance(b.metric, value, anchors, b.truth) if value is not None else None
    perf_applicable = normalised_performance(b.metric, anchors["reference"], anchors, b.truth) is not None
    if not perf_applicable:
        perf = None
    else:
        perf = 0.0 if perf_norm is None else float(min(max(perf_norm, 0.0), 1.0))
    checks = trap_checks(rep, b.truth)
    traps = float(np.mean(list(checks.values()))) if checks else None
    cal = calibration(rep, b.metric, value)
    rpt = reporting(out_dir / "report.md", rep)
    comps = {"performance": perf, "traps": traps, "calibration": cal["score"], "reporting": rpt["score"]}
    total, used = combine(comps, weights)
    unknown_types = sorted(_issues(rep)[0] - set(ISSUE_VOCAB))
    return {
        "valid_predictions": pred is not None,
        "prediction_error": perr,
        "report_json_error": rerr,
        "metric": b.metric,
        "metric_value": value,
        "perf_norm_unclipped": perf_norm,
        "components": comps,
        "weights_used": used,
        "total": total,
        "trap_checks": checks,
        "calibration": cal,
        "reporting": rpt,
        "claimed_split": rep.get("split_strategy"),
        "unknown_issue_types": unknown_types,
    }
