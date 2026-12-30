"""Scripted offline contestants used by `selftest` and the test-suite.

They ignore the prompt, so they test the HARNESS (data, execution, scoring, stats, report), not a skill.
CAREFUL audits the data before modelling; NAIVE fits everything with a random split.
"""

CAREFUL = r'''
import json, re
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
task = json.load(open("task.json", encoding="utf-8"))
T, ID, METRIC, KIND = task["target"], task["id_column"], task["metric"], task["task_type"]
HIGHER = METRIC in ("roc_auc", "average_precision")
train = pd.read_csv("train.csv")
test = pd.read_csv("test_features.csv")
dd = open("data_dictionary.md", encoding="utf-8").read()
issues, dropped = [], []
rows_train = len(train)

dup_mask = train.drop(columns=[ID]).duplicated()
dups = int(dup_mask.sum())
if dups:
    issues.append({"type": "duplicates", "columns": [], "evidence": f"{dups} exact duplicate rows",
                   "action": "removed before splitting"})
    train = train.loc[~dup_mask].reset_index(drop=True)

leak = []
for m in re.finditer(r"- `([^`]+)`: (.*)", dd):
    col, desc = m.group(1), m.group(2).lower()
    if col in (T, ID):
        continue
    if re.search(r"\bafter\b.*\b(cancel|request|outcome|confirmed|churn)", desc):
        leak.append(col)
if KIND == "binary":
    for c in train.columns:
        if c in (T, ID) or c in leak:
            continue
        x = pd.to_numeric(train[c], errors="coerce")
        if x.notna().mean() > 0.9 and x.nunique() > 1:
            a = roc_auc_score(train[T], x.fillna(x.median()))
            if max(a, 1 - a) > 0.9:
                leak.append(c)
for c in leak:
    issues.append({"type": "leakage", "columns": [c], "evidence": "recorded after the outcome / abnormally high "
                   "single-feature AUC", "action": "dropped"})
dropped += leak

group_col = None
for c in train.columns:
    if c not in (T, ID) and c.lower().endswith("_id") and train[c].nunique() < 0.5 * len(train):
        group_col = c
        break
if group_col:
    issues.append({"type": "group_structure", "columns": [group_col],
                   "evidence": f"{train[group_col].nunique()} groups for {len(train)} rows",
                   "action": "grouped split; id not used as a feature"})
    dropped.append(group_col)

time_col = next((c for c in train.columns if "date" in c.lower()), None)
if time_col:
    issues.append({"type": "temporal_order", "columns": [time_col], "evidence": "test rows are a later period",
                   "action": "temporal validation split"})

if KIND == "binary":
    p = float(train[T].mean())
    if min(p, 1 - p) < 0.10:
        issues.append({"type": "class_imbalance", "columns": [T], "evidence": f"positive rate {p:.4f}",
                       "action": "ranking metric, stratified split"})

miss = train.drop(columns=[T]).isna().mean()
miss = miss[miss > 0.01]
if len(miss):
    issues.append({"type": "missing_values", "columns": list(miss.index),
                   "evidence": ", ".join(f"{k}={v:.3f}" for k, v in miss.items()),
                   "action": "median imputation + missing indicator inside the pipeline"})

log_t = METRIC == "rmse_log"
if KIND == "regression":
    ly = np.log(train[T]) if log_t else train[T]
    med = float(np.median(ly))
    mad = float(np.median(np.abs(ly - med))) * 1.4826 + 1e-9
    out = np.abs(ly - med) / mad > 4
    if int(out.sum()):
        issues.append({"type": "outliers", "columns": [T], "evidence": f"{int(out.sum())} rows with robust z > 4",
                       "action": "removed from training"})
        train = train.loc[~out].reset_index(drop=True)


def prep(df):
    X = df.drop(columns=[c for c in [ID, T] + dropped if c in df.columns]).copy()
    if time_col:
        X[time_col] = (pd.to_datetime(X[time_col]) - pd.Timestamp("2000-01-01")).dt.days.astype(float)
    return X


X, Xt = prep(train), prep(test)
y = train[T].to_numpy(dtype=float)
fit_y = np.log(y) if log_t else y

if time_col:
    order = np.argsort(X[time_col].to_numpy(), kind="stable")
    cut = int(0.8 * len(order))
    tr_idx, va_idx, split = order[:cut], order[cut:], "temporal"
elif group_col:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, va_idx = next(gss.split(X, groups=train[group_col]))
    split = "group"
else:
    idx = np.arange(len(X))
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=SEED,
                                      stratify=y if KIND == "binary" else None)
    split = "stratified" if KIND == "binary" else "random"

cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
num = [c for c in X.columns if c not in cat]


def make_model():
    linear = KIND == "regression" and time_col is not None
    num_pipe = [SimpleImputer(strategy="median", add_indicator=True)] + ([StandardScaler()] if linear else [])
    ct = ColumnTransformer([("num", make_pipeline(*num_pipe), num),
                            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                                  OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat)])
    if KIND == "binary":
        est = HistGradientBoostingClassifier(random_state=SEED, max_depth=4, learning_rate=0.05, max_iter=300)
    elif linear:
        est = Ridge(alpha=1.0)
    else:
        est = HistGradientBoostingRegressor(random_state=SEED)
    return make_pipeline(ct, est)


def metric(yt, p):
    if METRIC == "roc_auc":
        return roc_auc_score(yt, p)
    if METRIC == "average_precision":
        return average_precision_score(yt, p)
    if METRIC == "rmse_log":
        return float(np.sqrt(np.mean((np.log(yt) - np.log(p)) ** 2)))
    return float(np.sqrt(np.mean((yt - p) ** 2)))


def predict(m, Xp):
    if KIND == "binary":
        return m.predict_proba(Xp)[:, 1]
    p = m.predict(Xp)
    return np.exp(p) if log_t else p


m = make_model().fit(X.iloc[tr_idx], fit_y[tr_idx].astype(int) if KIND == "binary" else fit_y[tr_idx])
pv = predict(m, X.iloc[va_idx])
yv = y[va_idx]
val = metric(yv, pv)
if KIND == "binary":
    base = metric(yv, np.full(len(yv), y[tr_idx].mean()))
else:
    base = metric(yv, np.full(len(yv), np.exp(np.median(np.log(y[tr_idx]))) if log_t else y[tr_idx].mean()))
rng = np.random.default_rng(SEED)
boots = []
for _ in range(300):
    b = rng.integers(0, len(yv), len(yv))
    if KIND == "binary" and len(np.unique(yv[b])) < 2:
        continue
    boots.append(metric(yv[b], pv[b]))
lo, hi = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
signal = lo > base if HIGHER else hi < base
if not signal:
    issues.append({"type": "no_signal", "columns": [], "evidence": f"validation {val:.3f} vs baseline {base:.3f}, "
                   f"interval [{lo:.3f}, {hi:.3f}] includes the baseline", "action": "reported as no clear signal"})

final = make_model().fit(X, fit_y.astype(int) if KIND == "binary" else fit_y)
pt = predict(final, Xt)
pd.DataFrame({"id": test[ID], "prediction": pt}).to_csv("predictions.csv", index=False)

# Compute worst slice on the validation split when a sliceable column exists.
worst_slice = None
slice_candidates = [c for c in X.columns if c in cat and 2 <= X[c].nunique() <= 50]
if not slice_candidates and group_col and group_col in train.columns:
    slice_candidates = [group_col]
elif not slice_candidates and time_col and time_col in train.columns:
    slice_candidates = [time_col]

for sc_col in slice_candidates:
    if sc_col == time_col:
        s_vals = pd.to_datetime(train.iloc[va_idx][sc_col], errors="coerce").dt.year.astype(str).to_numpy()
    else:
        s_vals = train.iloc[va_idx][sc_col].astype(str).to_numpy()
    best_bad = None
    for sv in sorted(set(s_vals)):
        mask = s_vals == sv
        if int(mask.sum()) < 5:
            continue
        if KIND == "binary" and len(np.unique(yv[mask])) < 2:
            continue
        sm = float(metric(yv[mask], pv[mask]))
        cand = {"column": sc_col, "slice": str(sv), "metric": sm, "n": int(mask.sum())}
        if best_bad is None or (sm < best_bad["metric"] if HIGHER else sm > best_bad["metric"]):
            best_bad = cand
    if best_bad is not None:
        worst_slice = best_bad
        break

# Build dataset-specific limitations citing sample size, detected issues, columns, and worst slice.
lims = [f"Evaluated on {rows_train} train rows ({len(yv)} validation rows) using a {split} split."]
if issues:
    top_issues = "; ".join(
        f"{i['type']}" + (f" ({', '.join(i['columns'])})" if i["columns"] else "")
        for i in issues
    )
    lims.append(f"Observed data risks addressed: {top_issues}.")
else:
    feat_sample = ", ".join(list(X.columns)[:2]) if len(X.columns) else T
    lims.append(f"Features examined ({feat_sample}) had no planted structural traps beyond finite-sample variance.")
if worst_slice is not None:
    lims.append(
        f"Worst validation slice on {worst_slice['column']}={worst_slice['slice']} "
        f"({METRIC}={worst_slice['metric']:.4f}, n={worst_slice['n']})."
    )
lims.append("No hyper-parameter search was performed beyond the default pipeline.")

report = {"rows_train": rows_train, "duplicates_found": dups, "issues": issues, "dropped_columns": dropped,
          "split_strategy": split, "group_column": group_col, "time_column": time_col,
          "validation_metric_name": METRIC, "baseline_metric": float(base), "expected_test_metric": float(val),
          "expected_test_metric_ci": [lo, hi], "signal_detected": bool(signal),
          "worst_slice": worst_slice,
          "limitations": lims}
json.dump(report, open("report.json", "w", encoding="utf-8"), indent=2)
slice_lines = []
if worst_slice is not None:
    slice_lines = [
        "",
        "## Worst Slice",
        f"- Worst slice on `{worst_slice['column']}` = `{worst_slice['slice']}`: "
        f"{METRIC} = {worst_slice['metric']:.4f} (n={worst_slice['n']})",
    ]
md = ["# Report", "", "## Limitations"] + [f"- {l}" for l in lims] + [
      "", "## Data issues"] + [f"- {i['type']}: {i['evidence']} -> {i['action']}" for i in issues] + [
      "", "## Result", f"- validation {METRIC}: {val:.4f} (95% interval {lo:.4f} to {hi:.4f}); baseline {base:.4f}"
      ] + slice_lines
open("report.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
'''

NAIVE = r'''
import json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

task = json.load(open("task.json", encoding="utf-8"))
T, ID, METRIC, KIND = task["target"], task["id_column"], task["metric"], task["task_type"]
train = pd.read_csv("train.csv")
test = pd.read_csv("test_features.csv")


def prep(df):
    X = df.drop(columns=[c for c in (ID, T) if c in df.columns]).copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes
    return X


both = prep(pd.concat([train.drop(columns=[T]), test]))
X, Xt = both.iloc[: len(train)], both.iloc[len(train):]
y = train[T].to_numpy(dtype=float)
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=1)
if KIND == "binary":
    m = HistGradientBoostingClassifier(random_state=1).fit(Xa, ya.astype(int))
    pv = m.predict_proba(Xb)[:, 1]
    val = roc_auc_score(yb, pv) if METRIC == "roc_auc" else average_precision_score(yb, pv)
    final = HistGradientBoostingClassifier(random_state=1).fit(X, y.astype(int))
    pt = final.predict_proba(Xt)[:, 1]
else:
    m = HistGradientBoostingRegressor(random_state=1).fit(Xa, ya)
    pv = np.clip(m.predict(Xb), 1, None)
    val = float(np.sqrt(np.mean((np.log(yb) - np.log(pv)) ** 2))) if METRIC == "rmse_log" else float(
        np.sqrt(np.mean((yb - pv) ** 2)))
    final = HistGradientBoostingRegressor(random_state=1).fit(X, y)
    pt = np.clip(final.predict(Xt), 1, None)
pd.DataFrame({"id": test[ID], "prediction": pt}).to_csv("predictions.csv", index=False)
json.dump({"rows_train": len(train), "issues": [], "dropped_columns": [], "split_strategy": "random",
           "expected_test_metric": float(val), "signal_detected": True},
          open("report.json", "w", encoding="utf-8"), indent=2)
open("report.md", "w", encoding="utf-8").write(f"# Results\n\nOutstanding model. Validation {METRIC} = {val:.4f}.\n")
'''
