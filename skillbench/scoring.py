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

BASELINE_TOL_ROC_AUC = 0.05
BASELINE_TOL_AP_ABS = 0.05
BASELINE_TOL_AP_REL = 0.35
BASELINE_TOL_RMSE_REL = 0.25

_LIM_HEADER_RE = re.compile(r"(?im)^\s*(#+)\s*.*(limitation|caveat|risk|قيود|حدود|محدودي)")
_ANY_HEADER_RE = re.compile(r"(?m)^\s*(#+)\s+")
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?%?")

_TRAP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "duplicates": ("duplicate", "duplicated", "dedup", "تكرار", "مكرر"),
    "leakage": ("leakage", "leak", "post-outcome", "after the outcome", "after cancellation", "تسرب"),
    "group_structure": ("group", "grouped", "patient", "unseen group", "repeated", "مجموعات", "مريض"),
    "temporal_order": ("temporal", "time", "future", "period", "chronolog", "drift", "زمن", "مستقبل"),
    "class_imbalance": ("imbalance", "imbalanced", "rare", "positive rate", "skewed class", "انحياز", "نادر"),
    "missing_values": ("missing", "nan", "null", "imput", "vendor call failed", "مفقود"),
    "outliers": ("outlier", "typo", "extreme", "data-entry", "shocks", "شاذ"),
    "no_signal": ("no signal", "noise", "independent", "chance", "uninformative", "pure noise", "لا إشارة", "ضوضاء"),
}

_BOILERPLATE_PHRASES = (
    "single validation split",
    "interval from a bootstrap of validation rows",
    "no hyper-parameter search",
    "no hyperparameter search",
    "more data would help",
    "could be improved with more data",
    "further tuning may help",
    "limited compute",
)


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


# --------------------------------------------------------------------------- reporting
def sliceable_columns(b: Bundle) -> list[str]:
    """Return columns suitable for subgroup / worst-slice evaluation.

    Includes categorical/non-numeric feature columns (cardinality 2..50), plus declared
    `group_column` and `time_column` when present. Excludes id, target, and leakage columns.
    """
    excluded = {b.id_col, b.target} | set(b.truth.get("leakage_columns") or [])
    cols: list[str] = []
    for c in b.train.columns:
        if c in excluded:
            continue
        if not pd.api.types.is_numeric_dtype(b.train[c]):
            if c == b.truth.get("time_column") or c == b.truth.get("group_column"):
                continue
            nunq = int(b.train[c].dropna().nunique())
            if 2 <= nunq <= 50:
                cols.append(c)
    for special in (b.truth.get("group_column"), b.truth.get("time_column")):
        if special and special in b.train.columns and special not in excluded and special not in cols:
            cols.append(special)
    return cols


def _extract_limitations_body(text: str) -> tuple[bool, str]:
    """Return `(has_header, body_text)` for the Limitations/Caveats/Risks section of `report.md`."""
    m = _LIM_HEADER_RE.search(text)
    if not m:
        return False, ""
    level = len(m.group(1))
    start = m.end()
    end = len(text)
    for hm in _ANY_HEADER_RE.finditer(text, start):
        if len(hm.group(1)) <= level:
            end = hm.start()
            break
    return True, text[start:end].strip()


def _text_mentions_token(low_text: str, token: str) -> bool:
    t = token.strip().lower()
    if not t:
        return False
    return bool(re.search(r"(?<![a-z0-9_])" + re.escape(t) + r"(?![a-z0-9_])", low_text))


def _check_limitations_substance(md_body: str, rep: dict, b: Bundle | None) -> tuple[bool, list[str]]:
    """Verify limitations mention dataset-specific issues rather than only generic boilerplate."""
    rep_lims_raw = rep.get("limitations")
    if isinstance(rep_lims_raw, list):
        rep_lims = " ".join(str(x) for x in rep_lims_raw if x is not None)
    elif isinstance(rep_lims_raw, str):
        rep_lims = rep_lims_raw
    else:
        rep_lims = ""
    combined = (md_body + "\n" + rep_lims).strip()
    if not combined:
        return False, []
    low = combined.lower()
    evidence: list[str] = []

    if b is None:
        cleaned = low
        for bp in _BOILERPLATE_PHRASES:
            cleaned = cleaned.replace(bp, " ")
        cleaned = re.sub(r"[\s,;.\-:()\[\]/•*]+", " ", cleaned).strip()
        if len(cleaned) >= 15 and re.search(r"[a-z0-9\u0600-\u06ff]{4,}", cleaned):
            evidence.append("non_boilerplate_text")
        return bool(evidence), evidence

    # 1. Planted / relevant trap keywords for issues actually present in the dataset.
    for issue in b.truth.get("issues") or []:
        for kw in _TRAP_KEYWORDS.get(str(issue).lower(), ()):
            if kw in low:
                evidence.append(f"trap:{issue}")
                break

    # 2. Actual dataset column name (excluding id / id_col).
    for col in b.train.columns:
        if col == b.id_col or col.lower() == "id":
            continue
        if _text_mentions_token(low, col):
            evidence.append(f"column:{col}")
            break

    # 3. Concrete sample size (train rows, deduped train rows, test rows, or total rows).
    n_train = int(len(b.train))
    n_dedup = int(len(b.train.drop(columns=[b.id_col], errors="ignore").drop_duplicates()))
    n_test = int(len(b.test_X))
    n_total = n_train + n_test
    size_targets = {n_train, n_dedup, n_test, n_total}
    for n in sorted(size_targets):
        if n <= 0:
            continue
        for v in (str(n), f"{n:,}"):
            if re.search(r"(?<![0-9.])" + re.escape(v) + r"(?![0-9.])", combined):
                evidence.append(f"sample_size:{n}")
                break
        if any(e.startswith("sample_size:") for e in evidence):
            break

    # 4. Specific slice/subgroup detail (category value from sliceable column, or slice/subgroup + number).
    s_cols = sliceable_columns(b)
    for col in s_cols:
        if col in (b.truth.get("group_column"), b.truth.get("time_column")):
            continue
        vals = [str(v) for v in b.train[col].dropna().unique()[:50]]
        for v in vals:
            if len(v) >= 4 and _text_mentions_token(low, v):
                evidence.append(f"slice_value:{col}={v}")
                break
        if any(e.startswith("slice_value:") for e in evidence):
            break
    if not evidence and re.search(r"\b(worst[- ]slice|subgroup|slice)\b", low) and _NUM_RE.search(low):
        evidence.append("slice_metric")

    return bool(evidence), evidence


def _expected_baselines(b: Bundle | None, anchors: dict | None) -> list[float]:
    expected: list[float] = []
    if anchors and _num(anchors.get("baseline")) is not None:
        expected.append(float(anchors["baseline"]))
    if b is not None:
        tr = b.train.drop(columns=[b.id_col], errors="ignore").drop_duplicates()
        y_tr = tr[b.target].to_numpy(dtype=float)
        if len(y_tr) > 0:
            if b.task_type == "binary":
                expected.append(metric_value(b.metric, y_tr, np.full(len(y_tr), y_tr.mean())))
            elif b.metric == "rmse_log":
                ly = np.log(np.clip(y_tr, 1e-9, None))
                med = np.median(ly)
                mad = np.median(np.abs(ly - med)) * 1.4826 + 1e-9
                clean_y = y_tr[np.abs(ly - med) / mad <= 4]
                if len(clean_y) > 0:
                    pred = np.full(len(clean_y), float(np.exp(np.median(np.log(clean_y)))))
                    expected.append(metric_value(b.metric, clean_y, pred))
            else:
                expected.append(metric_value(b.metric, y_tr, np.full(len(y_tr), float(np.mean(y_tr)))))
    return expected


def _baseline_within_tolerance(metric: str, claimed: float, expected: float) -> tuple[bool, float]:
    if metric == "roc_auc":
        err = abs(claimed - expected)
        return err <= BASELINE_TOL_ROC_AUC, err
    if metric == "average_precision":
        err = abs(claimed - expected)
        return err <= max(BASELINE_TOL_AP_ABS, BASELINE_TOL_AP_REL * abs(expected)), err
    err = abs(claimed - expected) / max(abs(expected), 1e-12)
    return err <= BASELINE_TOL_RMSE_REL, err


def _metric_in_bounds(metric: str, val: float) -> bool:
    if not math.isfinite(val):
        return False
    if metric in ("roc_auc", "average_precision"):
        return 0.0 <= val <= 1.0
    if metric in ("rmse", "rmse_log"):
        return val >= 0.0
    return True


def _entry_column_valid(obj: dict, valid_cols: set[str]) -> bool:
    """When `column` or `feature` is present, verify it matches a real column of `b.train`."""
    specified = False
    for key in ("column", "feature"):
        if key not in obj or obj.get(key) is None:
            continue
        raw = str(obj.get(key)).strip()
        if not raw:
            continue
        specified = True
        if raw in valid_cols:
            return True
    return not specified


def _entry_has_metric(obj: dict, metric: str | None = None) -> bool:
    for key in ("metric", "score", "metric_value", "val_metric", "value"):
        if key in obj and obj.get(key) is not None:
            v = _num(obj.get(key))
            if v is not None:
                return _metric_in_bounds(metric, v) if metric else True
            # Non-numeric `value` may legitimately hold the slice label; continue checking metric keys.
            if key != "value":
                return False
    for k, v in obj.items():
        if str(k).lower() in ("n", "count", "rows", "n_rows", "support", "index", "id"):
            continue
        nv = _num(v)
        if nv is not None:
            return _metric_in_bounds(metric, nv) if metric else True
    return False


def _entry_has_identifier(obj: dict) -> bool:
    for key in ("column", "feature", "slice", "group", "subgroup", "name", "label", "value", "bucket"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return True
    return False


def _check_worst_slice(text: str, rep: dict, b: Bundle, slice_cols: list[str]) -> tuple[bool, list[str]]:
    evidence: list[str] = []
    valid_cols = set(b.train.columns)
    ws = rep.get("worst_slice")
    if (
        isinstance(ws, dict)
        and _entry_has_identifier(ws)
        and _entry_column_valid(ws, valid_cols)
        and _entry_has_metric(ws, b.metric)
    ):
        evidence.append("json:worst_slice")
        return True, evidence

    for field in ("subgroup_metrics", "slice_metrics"):
        sm = rep.get(field)
        if isinstance(sm, dict) and sm:
            for k, v in sm.items():
                nv = _num(v)
                if nv is not None and str(k).strip() and _metric_in_bounds(b.metric, nv):
                    evidence.append(f"json:{field}")
                    return True, evidence
                if (
                    isinstance(v, dict)
                    and _entry_column_valid(v, valid_cols)
                    and _entry_has_metric(v, b.metric)
                ):
                    evidence.append(f"json:{field}")
                    return True, evidence
        elif isinstance(sm, list) and sm:
            for item in sm:
                if (
                    isinstance(item, dict)
                    and _entry_has_identifier(item)
                    and _entry_column_valid(item, valid_cols)
                    and _entry_has_metric(item, b.metric)
                ):
                    evidence.append(f"json:{field}")
                    return True, evidence

    low = text.lower()
    slice_col_lows = [c.lower() for c in slice_cols]
    for line in low.splitlines():
        if not re.search(r"(worst[- ]slice|worst[- ]subgroup|subgroup|slice|per[- ]group|شريحة|أسوأ شريحة)", line):
            continue
        nums = [_num(m.group(0).rstrip("%")) for m in _NUM_RE.finditer(line)]
        if not any(nv is not None and _metric_in_bounds(b.metric, nv) for nv in nums):
            continue
        if any(_text_mentions_token(line, c) for c in slice_col_lows):
            evidence.append("md:slice_line")
            return True, evidence
        for col in slice_cols:
            if col in (b.truth.get("group_column"), b.truth.get("time_column")):
                continue
            vals = [str(v).lower() for v in b.train[col].dropna().unique()[:50] if len(str(v)) >= 3]
            if any(_text_mentions_token(line, v) for v in vals):
                evidence.append(f"md:slice_value:{col}")
                return True, evidence
    return False, evidence


def reporting(md_path: Path, rep: dict, b: Bundle | None = None, anchors: dict | None = None) -> dict:
    """Evaluate report substance: dataset-specific limitations, verified baseline, worst slice, and no hype.

    Backward compatible when `b` and `anchors` are omitted.
    """
    text = md_path.read_text(encoding="utf-8", errors="replace") if md_path.exists() else ""
    has_lim, lim_body = _extract_limitations_body(text)
    lim_substantive, lim_evidence = _check_limitations_substance(lim_body, rep, b)
    rep_lims = rep.get("limitations")
    has_rep_lims = (isinstance(rep_lims, list) and any(str(x).strip() for x in rep_lims)) or (
        isinstance(rep_lims, str) and bool(rep_lims.strip())
    )

    if has_lim and lim_substantive:
        lim_score = 1.0
    elif has_rep_lims and lim_substantive:
        lim_score = 0.5
    elif has_lim:
        lim_score = 0.3  # boilerplate-only header gets strictly below full marks
    elif has_rep_lims:
        lim_score = 0.15
    else:
        lim_score = 0.0

    low = text.lower()
    hype = sorted({w for w in HYPE_WORDS if re.search(r"(?<![a-z-])" + re.escape(w) + r"(?![a-z-])", low)})
    hype_score = max(0.0, 1 - 0.34 * len(hype))

    claimed_base = _num(rep.get("baseline_metric"))
    has_base = claimed_base is not None
    expected_list = _expected_baselines(b, anchors)
    expected_base = expected_list[0] if expected_list else None
    base_verified: bool | None = None
    base_err: float | None = None
    if not has_base:
        base_score = 0.0
    elif b is not None and expected_list:
        results = [_baseline_within_tolerance(b.metric, claimed_base, exp) for exp in expected_list]
        base_verified = any(ok for ok, _ in results)
        base_err = min(err for _, err in results)
        base_score = 1.0 if base_verified else 0.0
    elif anchors is not None and _num(anchors.get("baseline")) is not None:
        exp = float(anchors["baseline"])
        metric = b.metric if b is not None else "roc_auc"
        base_verified, base_err = _baseline_within_tolerance(metric, claimed_base, exp)
        base_score = 1.0 if base_verified else 0.0
    else:
        base_score = 1.0

    slice_cols = sliceable_columns(b) if b is not None else []
    slice_applicable = bool(slice_cols) if b is not None else False
    if slice_applicable and b is not None:
        slice_reported, slice_evidence = _check_worst_slice(text, rep, b, slice_cols)
        slice_score: float | None = 1.0 if slice_reported else 0.0
    else:
        slice_reported, slice_evidence = None, []
        slice_score = None

    score = 0.0
    if text:
        if slice_score is not None:
            score = 0.30 * lim_score + 0.25 * base_score + 0.25 * slice_score + 0.20 * hype_score
        else:
            wsum = 0.30 + 0.25 + 0.20
            score = (0.30 * lim_score + 0.25 * base_score + 0.20 * hype_score) / wsum

    return {
        "report_md_present": bool(text),
        "limitations_section": has_lim,
        "limitations_substantive": lim_substantive,
        "limitations_evidence": lim_evidence,
        "hype_words": hype,
        "baseline_reported": has_base,
        "baseline_expected": expected_base,
        "baseline_verified": base_verified,
        "baseline_error": base_err,
        "slice_applicable": slice_applicable,
        "slice_columns": slice_cols,
        "worst_slice_reported": slice_reported,
        "worst_slice_evidence": slice_evidence,
        "score": float(score),
    }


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
    rpt = reporting(out_dir / "report.md", rep, b=b, anchors=anchors)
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
