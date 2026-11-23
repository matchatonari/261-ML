"""Reproducible tabular experiments; all learned transforms are fitted inside CV."""

import hashlib
import io
import json
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SOURCE = "https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction"
DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction"
SEED = 42
CAT = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
    "CityTier",
    "Complain",
]


def download_data(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "dataset.zip"
    if not archive.exists():
        req = urllib.request.Request(DOWNLOAD, headers={"User-Agent": "ML-Course/1.0"})
        with urllib.request.urlopen(req, timeout=120) as response:
            archive.write_bytes(response.read())
    if not zipfile.is_zipfile(archive):
        raise ValueError("Kaggle did not return ZIP; remove data/tabular/dataset.zip and retry.")
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith(".xlsx")]
        if len(names) != 1:
            raise ValueError(f"Expected one workbook, got {names}")
        raw = pd.read_excel(io.BytesIO(z.read(names[0])), sheet_name="E Comm")
    return raw, hashlib.sha256(archive.read_bytes()).hexdigest()


def prepare_data(raw):
    if not {"CustomerID", "Churn", *CAT}.issubset(raw.columns):
        raise ValueError("Unexpected dataset schema")
    if raw.Churn.isna().any() or set(raw.Churn.unique()) != {0, 1}:
        raise ValueError("Churn must be binary without missing labels")
    df = raw.copy()
    aliases = {
        "PreferredLoginDevice": {"Phone": "Mobile Phone"},
        "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
        "PreferedOrderCat": {"Mobile": "Mobile Phone"},
    }
    for col, mapping in aliases.items():
        df[col] = df[col].replace(mapping)
    X = df.drop(columns=["CustomerID", "Churn"])
    key = pd.util.hash_pandas_object(X, index=False)
    conflicts = df.Churn.groupby(key).nunique()
    bad = key.isin(conflicts[conflicts > 1].index)
    df = df.loc[~bad].drop_duplicates(subset=X.columns.tolist()).copy()
    for col in CAT:
        df[col] = df[col].astype("object")
    audit = {
        "raw_rows": len(raw),
        "clean_rows": len(df),
        "raw_duplicates_without_id": int(raw.drop(columns="CustomerID").duplicated().sum()),
        "conflicting_rows_removed": int(bad.sum()),
        "duplicate_rows_removed_after_normalization": int(len(raw) - bad.sum() - len(df)),
        "missing_cells": int(raw.isna().sum().sum()),
    }
    return df, audit


def make_pipeline(
    X,
    model="lr",
    scaler="standard",
    feature_range=(0, 1),
    imputer="median",
    pca=None,
    C=1.0,
    class_weight="balanced",
):
    if scaler not in {"standard", "minmax"}:
        raise ValueError("Unknown scaler")
    numeric = [c for c in X.columns if c not in CAT]
    scale = StandardScaler() if scaler == "standard" else MinMaxScaler(feature_range=feature_range)
    pre = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy=imputer, add_indicator=True)),
                        ("scale", scale),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CAT,
            ),
        ]
    )
    models = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "lr": LogisticRegression(C=C, class_weight=class_weight, max_iter=2000, random_state=SEED),
        "svm": SVC(C=C, class_weight=class_weight, kernel="rbf", random_state=SEED),
        "rf": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight=class_weight,
            n_jobs=1,
            random_state=SEED,
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            batch_size=128,
            learning_rate_init=0.001,
            max_iter=250,
            early_stopping=False,
            random_state=SEED,
        ),
    }
    return Pipeline(
        [
            ("preprocessor", pre),
            ("pca", "passthrough" if pca is None else PCA(n_components=pca, svd_solver="full")),
            ("model", models[model]),
        ]
    )


CONFIGS = [
    ("Dummy", {"model": "dummy"}),
    ("LR_standard", {"model": "lr"}),
    ("LR_minmax", {"model": "lr", "scaler": "minmax", "feature_range": (-1, 1)}),
    ("LR_PCA90", {"model": "lr", "pca": 0.90}),
    ("LR_PCA95_mean", {"model": "lr", "pca": 0.95, "imputer": "mean"}),
    ("SVM_C1", {"model": "svm", "C": 1.0}),
    ("SVM_C10", {"model": "svm", "C": 10.0}),
    ("RandomForest", {"model": "rf"}),
    ("MLP_64_32", {"model": "mlp"}),
]


def eda(raw, train, out):
    raw.isna().sum().rename("missing").to_csv(out / "missing.csv")
    train.describe(include="all").to_csv(out / "train_descriptive.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    raw.Churn.value_counts().sort_index().plot.bar(ax=axes[0], color=["#287a96", "#dd8946"])
    axes[0].set(title="Raw label distribution", xlabel="Churn", ylabel="Customers")
    missing = raw.isna().mean().mul(100)
    missing[missing > 0].sort_values().plot.barh(ax=axes[1], color="#287a96")
    axes[1].set(title="Missing values", xlabel="% of rows")
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=150)
    plt.close(fig)
    num = train.drop(columns=["CustomerID", "Churn"]).select_dtypes(include="number")
    num.hist(figsize=(13, 10), bins=25)
    plt.tight_layout()
    plt.savefig(out / "distributions.png", dpi=130)
    plt.close("all")
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    ((num < q1 - 1.5 * (q3 - q1)) | (num > q3 + 1.5 * (q3 - q1))).sum().to_csv(
        out / "iqr_outliers.csv"
    )
    corr = train.drop(columns="CustomerID").select_dtypes(include="number").corr()
    corr.to_csv(out / "correlation.csv")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "correlation.png", dpi=150)
    plt.close(fig)
    for col in CAT:
        train.groupby(col, dropna=False).Churn.agg(["size", "mean"]).to_csv(
            out / f"category_{col}.csv"
        )


def scores(y, pred, score):
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, score),
        "average_precision": average_precision_score(y, score),
    }


def run_tabular_pipeline(data_dir, output_dir=None):
    root = Path(output_dir or Path(data_dir).parent)
    out, features = root / "reports" / "tabular", root / "features" / "tabular"
    out.mkdir(parents=True, exist_ok=True)
    features.mkdir(parents=True, exist_ok=True)
    raw, digest = download_data(data_dir)
    df, audit = prepare_data(raw)
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df.Churn)
    Xtr, Xte = [s.drop(columns=["CustomerID", "Churn"]) for s in [train, test]]
    ytr, yte = train.Churn, test.Churn
    assert not set(pd.util.hash_pandas_object(Xtr, index=False)) & set(
        pd.util.hash_pandas_object(Xte, index=False)
    )
    audit.update(
        {
            "train_rows": len(train),
            "test_rows": len(test),
            "sha256": digest,
            "train_churn_rate": float(ytr.mean()),
            "test_churn_rate": float(yte.mean()),
        }
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    pd.concat(
        [train[["CustomerID"]].assign(split="train"), test[["CustomerID"]].assign(split="test")]
    ).to_csv(out / "split.csv", index=False)
    eda(raw, train, out)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    rows, models = [], {}
    for name, config in CONFIGS:
        print("Cross-validation:", name, flush=True)
        model = make_pipeline(Xtr, **config)
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always", ConvergenceWarning)
            result = cross_validate(
                model,
                Xtr,
                ytr,
                cv=cv,
                n_jobs=1,
                scoring={"f1": "f1", "ap": "average_precision", "auc": "roc_auc"},
                error_score="raise",
            )
        rows.append(
            {
                "model": name,
                "cv_f1": result["test_f1"].mean(),
                "cv_f1_std": result["test_f1"].std(),
                "cv_ap": result["test_ap"].mean(),
                "cv_auc": result["test_auc"].mean(),
                "seconds": time.perf_counter() - start,
                "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in ws),
                "config": json.dumps(config),
            }
        )
        models[name] = model
    results = pd.DataFrame(rows).sort_values("cv_f1", ascending=False)
    results.to_csv(out / "cross_validation.csv", index=False)
    winner = results.loc[~results.model.isin(["Dummy", "MLP_64_32"])].iloc[0]["model"]
    final_rows, fitted = [], {}
    # Predeclared test comparison, never use test scores to choose configurations.
    for name in [winner, "MLP_64_32", "Dummy"]:
        model = clone(models[name])
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        score = (
            model.predict_proba(Xte)[:, 1]
            if hasattr(model, "predict_proba")
            else model.decision_function(Xte)
        )
        final_rows.append(
            {
                "model": name,
                **scores(yte, pred, score),
                "fit_seconds": time.perf_counter() - start,
                "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in ws),
            }
        )
        pd.DataFrame(
            {"CustomerID": test.CustomerID, "actual": yte, "prediction": pred, "score": score}
        ).to_csv(out / f"predictions_{name}.csv", index=False)
        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax, colorbar=False)
        ax.set_title(name)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{name}.png", dpi=150)
        plt.close(fig)
        fitted[name] = model
    final = pd.DataFrame(final_rows)
    final.to_csv(out / "test_results.csv", index=False)
    transform = fitted[winner][:-1]
    for label, X, y, ids in [
        ("train", Xtr, ytr, train.CustomerID),
        ("test", Xte, yte, test.CustomerID),
    ]:
        values = transform.transform(X).astype("float32")
        assert np.isfinite(values).all()
        np.save(features / f"X_{label}.npy", values)
        np.save(features / f"y_{label}.npy", y.to_numpy())
        np.save(features / f"customer_ids_{label}.npy", ids.to_numpy())
    (features / "metadata.json").write_text(
        json.dumps(
            {
                "model": winner,
                "columns": transform.get_feature_names_out().tolist(),
                "fit_on": "train only",
                "source": SOURCE,
                "sha256": digest,
                "seed": SEED,
            },
            indent=2,
        )
    )
    importance = permutation_importance(
        fitted[winner], Xte, yte, scoring="f1", n_repeats=5, random_state=SEED
    )
    pd.DataFrame(
        {
            "feature": Xte.columns,
            "mean": importance.importances_mean,
            "std": importance.importances_std,
        }
    ).sort_values("mean", ascending=False).to_csv(out / "importance.csv", index=False)
    mlp = fitted["MLP_64_32"].named_steps["model"]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(mlp.loss_curve_)
    ax.set(xlabel="Epoch", ylabel="Training loss", title="MLP (64, 32)")
    fig.tight_layout()
    fig.savefig(out / "mlp_loss.png", dpi=150)
    plt.close(fig)
    import importlib.metadata

    (out / "versions.json").write_text(
        json.dumps(
            {
                p: importlib.metadata.version(p)
                for p in ["numpy", "pandas", "scikit-learn", "matplotlib", "openpyxl"]
            },
            indent=2,
        )
    )
    print(final.to_string(index=False), flush=True)
    return {"audit": audit, "cv": results, "test": final, "winner": winner, "output": out}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/tabular")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    run_tabular_pipeline(args.data_dir, args.output_dir)
