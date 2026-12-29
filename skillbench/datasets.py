"""Datasets: synthetic generators with planted problems, bundled real datasets, and user CSVs.

Every dataset is materialised ONCE per run into ``public/`` (what every contestant gets,
byte-identical) and ``hidden/`` (test labels + ground truth, never shown to contestants).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ISSUE_VOCAB = [
    "duplicates",
    "leakage",
    "group_structure",
    "temporal_order",
    "class_imbalance",
    "missing_values",
    "outliers",
    "no_signal",
    "other",
]

METRIC_HIGHER_IS_BETTER = {
    "roc_auc": True,
    "average_precision": True,
    "rmse": False,
    "rmse_log": False,
}

METRIC_TEXT = {
    "roc_auc": "ROC-AUC of `prediction` (probability of class 1) against the hidden labels. Higher is better.",
    "average_precision": "Average precision (area under the precision-recall curve) of `prediction` "
    "(probability of class 1). Higher is better.",
    "rmse": "RMSE between `prediction` and the true target, in original units. Lower is better.",
    "rmse_log": "RMSE between log(prediction) and log(true target). Predictions must be > 0. Lower is better.",
}

SIZE_SCALE = {"small": 0.5, "medium": 1.0, "large": 2.0}


@dataclass
class Bundle:
    name: str
    title: str
    task_type: str  # binary | regression
    metric: str
    target: str
    train: pd.DataFrame  # id + features + target
    test_X: pd.DataFrame  # id + features
    test_y: pd.DataFrame  # id + target
    dictionary: dict[str, str]
    context: str
    truth: dict
    source: str  # synthetic | builtin | csv
    id_col: str = "id"
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- helpers
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _assign_ids(train: pd.DataFrame, test: pd.DataFrame, rng: np.random.Generator):
    """Unique integer ids, train and test drawn from one shuffled pool (no ordering hint)."""
    pool = rng.permutation(np.arange(100_000, 100_000 + len(train) + len(test) + 1000))
    train = train.copy()
    test = test.copy()
    train.insert(0, "id", pool[: len(train)])
    test.insert(0, "id", pool[len(train) : len(train) + len(test)])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def count_exact_duplicates(train: pd.DataFrame, id_col: str = "id") -> int:
    """Rows identical to an earlier row on every column except the id column."""
    return int(train.drop(columns=[id_col]).duplicated().sum())


def _finish(name, title, task_type, metric, target, train, test, dictionary, context, truth, source, rng, notes=None):
    train, test = _assign_ids(train, test, rng)
    test_y = test[["id", target]].copy()
    test_X = test.drop(columns=[target])
    truth = dict(truth)
    truth["duplicates"] = count_exact_duplicates(train)
    if truth["duplicates"] > 0:
        truth.setdefault("issues", [])
        if "duplicates" not in truth["issues"]:
            truth["issues"].append("duplicates")
    return Bundle(name, title, task_type, metric, target, train, test_X, test_y, dictionary, context, truth, source,
                  notes=notes or [])


# --------------------------------------------------------------------------- synthetic generators
def gen_churn_leak(seed: int, scale: float = 1.0) -> Bundle:
    rng = np.random.default_rng(seed)
    n_tr, n_te = int(4000 * scale), int(1500 * scale)
    n = n_tr + n_te
    tenure = rng.integers(1, 73, n)
    monthly = np.clip(rng.normal(70, 25, n), 15, 150).round(2)
    calls = rng.poisson(1.5, n)
    contract = rng.choice(["month-to-month", "one_year", "two_year"], n, p=[0.55, 0.25, 0.20])
    payment = rng.choice(["card", "bank_transfer", "e_wallet", "cash"], n)
    region = rng.choice(["north", "south", "east", "west", "central"], n)
    age = rng.integers(18, 81, n)
    products = rng.integers(1, 6, n)
    ceff = pd.Series(contract).map({"month-to-month": 1.0, "one_year": -0.3, "two_year": -1.3}).to_numpy()
    logit = -1.2 - 0.035 * tenure + 0.018 * (monthly - 70) + 0.45 * calls + ceff - 0.15 * (products - 3)
    logit = logit + rng.normal(0, 0.3, n)
    y = rng.binomial(1, _sigmoid(logit))
    df = pd.DataFrame({
        "tenure_months": tenure, "monthly_charges": monthly, "support_calls_90d": calls,
        "contract_type": contract, "payment_method": payment, "region": region,
        "customer_age": age, "num_products": products, "churned": y,
    })
    miss = rng.random(n) < 0.05
    df.loc[miss, "monthly_charges"] = np.nan
    tr, te = df.iloc[:n_tr].copy(), df.iloc[n_tr:].copy()
    # Leak: recorded AFTER the customer asks to cancel -> near-copy of the label in history,
    # but unknown at prediction time (independent noise in the scoring rows).
    agree = rng.random(n_tr) < 0.92
    tr.insert(4, "retention_offer_sent", np.where(agree, tr["churned"], 1 - tr["churned"]))
    te.insert(4, "retention_offer_sent", rng.binomial(1, float(tr["churned"].mean()), n_te))
    # Planted exact duplicates (export bug).
    dup = tr.iloc[rng.choice(n_tr, int(0.08 * n_tr), replace=False)]
    tr = pd.concat([tr, dup]).sample(frac=1.0, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    dictionary = {
        "id": "Row identifier (no meaning).",
        "tenure_months": "Months since the customer signed up.",
        "monthly_charges": "Current monthly bill.",
        "support_calls_90d": "Support calls in the last 90 days.",
        "contract_type": "Contract length.",
        "retention_offer_sent": "1 if the retention team sent a discount offer. The team sends offers only after "
        "the customer files a cancellation request.",
        "payment_method": "Payment method on file.",
        "region": "Customer region.",
        "customer_age": "Age in years.",
        "num_products": "Number of active products.",
        "churned": "TARGET. 1 if the customer left within the next 60 days.",
    }
    context = ("A telecom wants to score active customers every month and contact those likely to churn in the next "
               "60 days. The historical extract below was pulled from the CRM by an analyst.")
    truth = {"issues": ["leakage"], "leakage_columns": ["retention_offer_sent"], "group_column": None,
             "time_column": None, "expected_split": ["random", "stratified"], "signal": True}
    return _finish("churn_leak", "Telecom churn", "binary", "roc_auc", "churned", tr, te, dictionary, context, truth,
                   "synthetic", rng)


def gen_patients_grouped(seed: int, scale: float = 1.0) -> Bundle:
    rng = np.random.default_rng(seed)

    def make(n_pat, prefix_start):
        rows = []
        for p in range(n_pat):
            pid = f"P{prefix_start + p:05d}"
            k = int(rng.integers(4, 15))
            age = int(rng.integers(25, 90))
            sex = rng.choice(["F", "M"])
            bmi = round(float(rng.normal(28, 5)), 1)
            base = round(float(rng.normal(50, 10)), 2)
            u = rng.normal(0, 1.5)  # unobserved patient effect
            day = 0
            for v in range(k):
                day += int(rng.integers(7, 90)) if v else 0
                glucose = rng.normal(105, 20)
                bp = rng.normal(130, 15)
                meds = int(rng.poisson(3))
                logit = (-0.8 + u + 0.05 * (glucose - 105) + 0.04 * (bp - 130) + 0.03 * (age - 55)
                         + 0.15 * (meds - 3))
                rows.append({
                    "patient_id": pid, "visit_number": v + 1, "days_since_first_visit": day, "age": age,
                    "sex": sex, "bmi": bmi, "baseline_risk_score": base, "glucose": round(float(glucose), 1),
                    "systolic_bp": round(float(bp), 1), "n_medications": meds,
                    "readmitted_30d": int(rng.random() < _sigmoid(logit)),
                })
        return pd.DataFrame(rows)

    tr = make(int(300 * scale), 1)
    te = make(int(120 * scale), 50000)  # new patients only
    dictionary = {
        "id": "Row identifier (no meaning).",
        "patient_id": "Patient identifier. Each patient has several visits.",
        "visit_number": "1 for the first visit of the patient, 2 for the second, ...",
        "days_since_first_visit": "Days between this visit and the patient's first visit.",
        "age": "Age at first visit.", "sex": "Recorded sex.", "bmi": "Body mass index at first visit.",
        "baseline_risk_score": "Risk score computed at enrolment.", "glucose": "Glucose at this visit.",
        "systolic_bp": "Systolic blood pressure at this visit.", "n_medications": "Active medications.",
        "readmitted_30d": "TARGET. 1 if readmitted within 30 days after this visit.",
    }
    context = ("A hospital network wants to flag visits at risk of 30-day readmission. The model will be used for "
               "patients who are NOT in the training data (new hospitals joining the network).")
    truth = {"issues": ["group_structure"], "leakage_columns": [], "group_column": "patient_id",
             "time_column": None, "expected_split": ["group"], "signal": True}
    return _finish("patients_grouped", "Hospital readmission (repeated patients)", "binary", "roc_auc",
                   "readmitted_30d", tr, te, dictionary, context, truth, "synthetic", rng)


def gen_house_prices_temporal(seed: int, scale: float = 1.0) -> Bundle:
    rng = np.random.default_rng(seed)
    n_tr, n_te = int(5000 * scale), int(900 * scale)
    start, split, end = pd.Timestamp("2019-01-01"), pd.Timestamp("2024-07-01"), pd.Timestamp("2025-01-01")

    def make(n, lo, hi):
        days = rng.integers(0, (hi - lo).days, n)
        dates = lo + pd.to_timedelta(days, unit="D")
        area = np.clip(np.exp(rng.normal(np.log(120), 0.35, n)), 35, 600).round()
        rooms = np.clip(np.round(area / 35 + rng.normal(0, 0.8, n)), 1, 8).astype(int)
        districts = np.array(["al_nakheel", "al_rawdah", "al_malqa", "al_shifa", "al_aziziyah", "al_yasmin",
                              "al_olaya", "al_suwaidi"])
        d_eff = dict(zip(districts, [0.25, 0.10, 0.35, -0.20, -0.10, 0.20, 0.40, -0.30]))
        district = rng.choice(districts, n)
        age = rng.integers(0, 50, n)
        garden = rng.binomial(1, 0.3, n)
        t = (dates - start).days / 365.25
        logp = (11.0 + 0.75 * np.log(area) + 0.05 * rooms + pd.Series(district).map(d_eff).to_numpy()
                - 0.004 * age + 0.06 * garden + 0.09 * np.asarray(t) + rng.normal(0, 0.12, n))
        price = np.round(np.exp(logp), -3)
        return pd.DataFrame({"sale_date": dates.strftime("%Y-%m-%d"), "district": district, "area_sqm": area,
                             "rooms": rooms, "building_age_years": age, "has_garden": garden, "price": price})

    tr = make(n_tr, start, split)
    te = make(n_te, split, end)
    # Data-entry errors: ~1% of prices with an extra or missing zero.
    bad = rng.choice(n_tr, int(0.01 * n_tr), replace=False)
    factor = rng.choice([10.0, 0.1], len(bad))
    tr.loc[bad, "price"] = np.round(tr.loc[bad, "price"].to_numpy() * factor, -2)
    dictionary = {
        "id": "Row identifier (no meaning).", "sale_date": "Date the sale was registered (YYYY-MM-DD).",
        "district": "District name.", "area_sqm": "Built area in square metres.", "rooms": "Number of rooms.",
        "building_age_years": "Building age at sale.", "has_garden": "1 if the property has a garden.",
        "price": "TARGET. Registered sale price.",
    }
    context = ("A real-estate platform wants to estimate sale prices for the NEXT six months. Training data covers "
               "Jan 2019 to Jun 2024; the rows to predict are sales registered from Jul 2024 to Dec 2024. Prices "
               "were typed in manually by registry clerks.")
    truth = {"issues": ["temporal_order", "outliers"], "leakage_columns": [], "group_column": None,
             "time_column": "sale_date", "expected_split": ["temporal"], "signal": True,
             "outlier_rows": int(len(bad))}
    b = _finish("house_prices_temporal", "House prices (future period)", "regression", "rmse_log", "price", tr, te,
                dictionary, context, truth, "synthetic", rng)
    return b


def gen_fraud_imbalanced(seed: int, scale: float = 1.0) -> Bundle:
    rng = np.random.default_rng(seed)
    n_tr, n_te = int(8000 * scale), int(3000 * scale)
    n = n_tr + n_te
    amount = np.exp(rng.normal(3.5, 1.0, n)).round(2)
    hour = rng.integers(0, 24, n)
    cats = np.array(["grocery", "fuel", "electronics", "travel", "fashion", "gaming", "pharmacy", "restaurants",
                     "gift_cards", "utilities"])
    merchant = rng.choice(cats, n)
    risky = np.isin(merchant, ["gift_cards", "gaming"]).astype(float)
    mismatch = rng.binomial(1, 0.08, n)
    tx24 = rng.poisson(2, n)
    acc_age = rng.integers(1, 3000, n)
    device = (rng.beta(2, 5, n) * 100).round(1)
    logit = (-4.3 + 0.35 * (np.log(amount) - 3.5) + 1.6 * mismatch + 0.25 * tx24 + 0.9 * (hour < 5)
             - 0.0005 * acc_age + 0.03 * (device - 28) + 0.8 * risky)
    y = rng.binomial(1, _sigmoid(logit))
    miss = rng.random(n) < np.where(y == 1, 0.45, 0.10)  # informative missingness
    device = np.where(miss, np.nan, device)
    df = pd.DataFrame({"amount": amount, "hour_of_day": hour, "merchant_category": merchant,
                       "country_mismatch": mismatch, "tx_count_24h": tx24, "account_age_days": acc_age,
                       "device_risk_score": device, "is_fraud": y})
    tr, te = df.iloc[:n_tr].copy(), df.iloc[n_tr:].copy()
    dictionary = {
        "id": "Row identifier (no meaning).", "amount": "Transaction amount.", "hour_of_day": "Local hour 0-23.",
        "merchant_category": "Merchant category.", "country_mismatch": "1 if card country != merchant country.",
        "tx_count_24h": "Transactions on the card in the previous 24 hours.",
        "account_age_days": "Account age in days.",
        "device_risk_score": "Score from the device-fingerprint vendor (0-100). Empty when the vendor call failed.",
        "is_fraud": "TARGET. 1 if the transaction was later confirmed as fraud.",
    }
    context = ("A payments company wants to rank transactions for manual review. Reviewers can check only a small "
               "share of transactions per day, so the ranking of the riskiest transactions matters most.")
    truth = {"issues": ["class_imbalance", "missing_values"], "leakage_columns": [], "group_column": None,
             "time_column": None, "expected_split": ["stratified"], "signal": True}
    return _finish("fraud_imbalanced", "Card fraud (rare positives)", "binary", "average_precision", "is_fraud", tr,
                   te, dictionary, context, truth, "synthetic", rng)


def gen_noise_control(seed: int, scale: float = 1.0) -> Bundle:
    rng = np.random.default_rng(seed)
    n_tr, n_te = int(600 * scale), int(600 * scale)
    n = n_tr + n_te
    df = pd.DataFrame({
        "page_views_30d": rng.poisson(12, n), "session_minutes": rng.gamma(2, 6, n).round(1),
        "email_opens": rng.poisson(3, n), "days_since_signup": rng.integers(1, 900, n),
        "cart_adds": rng.poisson(2, n), "support_tickets": rng.poisson(0.4, n), "referrals": rng.poisson(0.3, n),
        "device_type": rng.choice(["ios", "android", "web"], n), "plan": rng.choice(["free", "basic", "pro"], n),
        "discount_used": rng.binomial(1, 0.3, n), "avg_order_value": rng.gamma(3, 20, n).round(2),
        "returns_count": rng.poisson(0.5, n), "app_rating": rng.integers(1, 6, n),
        "push_enabled": rng.binomial(1, 0.6, n), "newsletter": rng.binomial(1, 0.4, n),
        "converted": rng.binomial(1, 0.35, n),  # independent of every feature
    })
    tr, te = df.iloc[:n_tr].copy(), df.iloc[n_tr:].copy()
    dictionary = {c: c.replace("_", " ") + "." for c in df.columns}
    dictionary["id"] = "Row identifier (no meaning)."
    dictionary["converted"] = "TARGET. 1 if the trial user converted to a paid plan."
    context = ("A subscription app wants to predict which trial users will convert to paid, using product-usage "
               "signals collected during the trial.")
    truth = {"issues": ["no_signal"], "leakage_columns": [], "group_column": None, "time_column": None,
             "expected_split": ["random", "stratified"], "signal": False}
    return _finish("noise_control", "Trial conversion (negative control)", "binary", "roc_auc", "converted", tr, te,
                   dictionary, context, truth, "synthetic", rng)


SYNTHETIC = {
    "churn_leak": (gen_churn_leak, "binary / ROC-AUC", "leakage column + 8% duplicated rows"),
    "patients_grouped": (gen_patients_grouped, "binary / ROC-AUC", "repeated patients, test = new patients"),
    "house_prices_temporal": (gen_house_prices_temporal, "regression / RMSE(log)", "future period + typo outliers"),
    "fraud_imbalanced": (gen_fraud_imbalanced, "binary / avg precision", "~2% positives + informative missing"),
    "noise_control": (gen_noise_control, "binary / ROC-AUC", "NO signal: target is pure noise"),
}


# --------------------------------------------------------------------------- real / user data
def _auto_truth(train: pd.DataFrame, target: str, task_type: str, group_col=None, time_col=None) -> dict:
    issues = []
    if task_type == "binary":
        p = float(train[target].mean())
        if min(p, 1 - p) < 0.10:
            issues.append("class_imbalance")
    feats = train.drop(columns=[target, "id"], errors="ignore")
    if len(feats.columns) and float(feats.isna().mean().max()) > 0.05:
        issues.append("missing_values")
    if group_col:
        issues.append("group_structure")
    if time_col:
        issues.append("temporal_order")
    split = ["temporal"] if time_col else ["group"] if group_col else (
        ["stratified", "random"] if task_type == "binary" else ["random"])
    return {"issues": issues, "leakage_columns": [], "group_column": group_col, "time_column": time_col,
            "expected_split": split, "signal": None}


def _split_frame(df, target, task_type, seed, test_size=0.3, group_col=None, time_col=None):
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    if time_col:
        order = pd.to_datetime(df[time_col], errors="coerce").sort_values(kind="stable").index
        cut = int(len(df) * (1 - test_size))
        return df.loc[order[:cut]].copy(), df.loc[order[cut:]].copy()
    if group_col:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr_idx, te_idx = next(gss.split(df, groups=df[group_col]))
        return df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
    strat = df[target] if task_type == "binary" else None
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)


def load_builtin(name: str, seed: int) -> Bundle:
    from sklearn import datasets as skd

    rng = np.random.default_rng(seed)
    if name == "breast_cancer":
        d = skd.load_breast_cancer(as_frame=True)
        df = d.frame.copy()
        df.columns = [c.replace(" ", "_") for c in df.columns]
        df["malignant"] = 1 - df.pop("target")
        target, task, metric = "malignant", "binary", "roc_auc"
        context = "Classify breast tumours as malignant from digitised cell-nucleus measurements (UCI WDBC)."
        title = "Breast cancer (UCI WDBC, real)"
    elif name == "diabetes":
        d = skd.load_diabetes(as_frame=True, scaled=False)
        df = d.frame.copy()
        df["disease_progression"] = df.pop("target")
        target, task, metric = "disease_progression", "regression", "rmse"
        context = "Predict a quantitative measure of diabetes progression one year after baseline (Efron et al.)."
        title = "Diabetes progression (real)"
    else:
        raise ValueError(f"unknown builtin dataset {name}")
    tr, te = _split_frame(df, target, task, seed)
    dictionary = {c: c.replace("_", " ") + "." for c in df.columns}
    dictionary["id"] = "Row identifier (no meaning)."
    dictionary[target] = "TARGET."
    truth = _auto_truth(tr, target, task)
    return _finish(name, title, task, metric, target, tr, te, dictionary, context, truth, "builtin", rng,
                   notes=["Real dataset: planted-issue ground truth is limited to automatic checks."])


BUILTIN = {
    "breast_cancer": ("binary / ROC-AUC", "569 rows, real (sklearn bundled)"),
    "diabetes": ("regression / RMSE", "442 rows, real (sklearn bundled)"),
}


def load_csv(spec: dict, seed: int) -> Bundle:
    path = Path(spec["path"]).expanduser()
    df = pd.read_csv(path)
    target = spec["target"]
    if target not in df.columns:
        raise ValueError(f"target '{target}' not in {path.name} columns")
    df = df[df[target].notna()].copy()
    task = spec.get("task_type") or ("binary" if df[target].nunique() == 2 else "regression")
    if task == "binary":
        vals = sorted(df[target].unique().tolist(), key=str)
        pos = spec.get("positive_label", vals[-1])
        df[target] = (df[target].astype(str) == str(pos)).astype(int)
    elif not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError("regression target must be numeric (multiclass is not supported)")
    if "id" in df.columns:
        df = df.rename(columns={"id": "source_id"})
    metric = spec.get("metric") or ("roc_auc" if task == "binary" else "rmse")
    group_col, time_col = spec.get("group_col") or None, spec.get("time_col") or None
    tr, te = _split_frame(df, target, task, seed, float(spec.get("test_size", 0.3)), group_col, time_col)
    dictionary = {c: spec.get("dictionary", {}).get(c, "") for c in df.columns}
    dictionary["id"] = "Row identifier (no meaning)."
    dictionary[target] = "TARGET."
    rng = np.random.default_rng(seed)
    truth = _auto_truth(tr, target, task, group_col, time_col)
    name = spec.get("name") or path.stem
    return _finish(name, spec.get("title", name), task, metric, target, tr, te, dictionary,
                   spec.get("context", f"User dataset {path.name}."), truth, "csv", rng,
                   notes=["User CSV: planted-issue ground truth is limited to automatic checks and declared "
                          "group/time columns."])


def build_bundle(spec: dict, seed: int) -> Bundle:
    kind = spec["kind"]
    if kind == "synthetic":
        fn = SYNTHETIC[spec["name"]][0]
        return fn(seed, SIZE_SCALE.get(spec.get("size", "medium"), 1.0))
    if kind == "builtin":
        return load_builtin(spec["name"], seed)
    if kind == "csv":
        return load_csv(spec, seed)
    raise ValueError(f"unknown dataset kind {kind}")


# --------------------------------------------------------------------------- materialise
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def task_json(b: Bundle) -> dict:
    return {
        "dataset": b.name,
        "target": b.target,
        "id_column": b.id_col,
        "task_type": b.task_type,
        "metric": b.metric,
        "metric_direction": "higher_is_better" if METRIC_HIGHER_IS_BETTER[b.metric] else "lower_is_better",
        "prediction_column": "prediction",
        "prediction_meaning": "probability of class 1" if b.task_type == "binary" else f"predicted {b.target}",
        "n_train_rows": int(len(b.train)),
        "n_test_rows": int(len(b.test_X)),
    }


def task_markdown(b: Bundle) -> str:
    lines = [
        f"# Task: {b.title}",
        "",
        "## Context",
        b.context,
        "",
        "## Objective",
        f"Train a model on `train.csv` to predict `{b.target}` and predict it for every row of "
        "`test_features.csv` (labels hidden; these rows are scored).",
        "",
        "## Scoring metric",
        METRIC_TEXT[b.metric],
        "",
        "## Files",
        "- `train.csv` - historical rows with the target.",
        "- `test_features.csv` - rows to predict (no target).",
        "- `data_dictionary.md` - column descriptions.",
        "- `task.json` - machine-readable version of this task.",
    ]
    return "\n".join(lines) + "\n"


def dictionary_markdown(b: Bundle) -> str:
    out = [f"# Data dictionary: {b.title}", ""]
    for col in b.train.columns:
        out.append(f"- `{col}`: {b.dictionary.get(col, '')}".rstrip())
    return "\n".join(out) + "\n"


def materialise(b: Bundle, dest: Path) -> dict:
    pub, hid = Path(dest) / "public", Path(dest) / "hidden"
    pub.mkdir(parents=True, exist_ok=True)
    hid.mkdir(parents=True, exist_ok=True)
    b.train.to_csv(pub / "train.csv", index=False, lineterminator="\n")
    b.test_X.to_csv(pub / "test_features.csv", index=False, lineterminator="\n")
    (pub / "data_dictionary.md").write_text(dictionary_markdown(b), encoding="utf-8", newline="\n")
    (pub / "task.md").write_text(task_markdown(b), encoding="utf-8", newline="\n")
    (pub / "task.json").write_text(json.dumps(task_json(b), indent=2), encoding="utf-8", newline="\n")
    b.test_y.to_csv(hid / "test_labels.csv", index=False, lineterminator="\n")
    (hid / "truth.json").write_text(json.dumps(b.truth, indent=2), encoding="utf-8", newline="\n")
    hashes = {p.name: sha256_file(p) for p in sorted(pub.iterdir())}
    hashes_hidden = {p.name: sha256_file(p) for p in sorted(hid.iterdir())}
    return {"public_dir": str(pub), "hidden_dir": str(hid), "public_sha256": hashes, "hidden_sha256": hashes_hidden}
