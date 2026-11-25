"""
Bài 1: Pipeline học máy cho dữ liệu dạng bảng (E-commerce Customer Churn).

Module này thực hiện trọn vẹn các bước:
1. Tải dữ liệu công khai từ Kaggle và làm sạch dữ liệu.
2. Phân tích khám phá dữ liệu (EDA) và lưu các biểu đồ PNG phục vụ báo cáo LaTeX.
3. Xây dựng sklearn Pipeline linh hoạt (Imputation, Scaling, One-Hot, PCA, Model).
4. So sánh các cấu hình bằng Stratified 3-Fold Cross-Validation trên tập train.
5. Đánh giá mô hình tốt nhất cùng MLP và Dummy một lần duy nhất trên tập test.
6. Lưu đặc trưng đã biến đổi ra định dạng .npy theo yêu cầu đề bài.
"""

import hashlib
import importlib.metadata
import io
import json
import time
import urllib.error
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

# ---------------------------------------------------------------------------
# Cấu hình hằng số và danh sách cột phân loại
# ---------------------------------------------------------------------------
SOURCE = (
    "https://www.kaggle.com/datasets/"
    "ankitverma2010/ecommerce-customer-churn-analysis-and-prediction"
)
DOWNLOAD = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "ankitverma2010/ecommerce-customer-churn-analysis-and-prediction"
)
SEED = 42

# CityTier (1, 2, 3) và Complain (0, 1) mang ý nghĩa phân nhóm nên xử lý như biến danh mục
CAT = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
    "CityTier",
    "Complain",
]

# Danh sách 10 cấu hình thử nghiệm (mỗi bước thay đổi có kiểm soát từng thành phần)
CONFIGS = [
    ("Dummy", {"model": "dummy"}),
    ("LR_standard", {"model": "lr"}),
    ("LR_minmax", {"model": "lr", "scaler": "minmax", "feature_range": (-1, 1)}),
    ("LR_mean", {"model": "lr", "imputer": "mean"}),
    ("LR_PCA95", {"model": "lr", "pca": 0.95}),
    ("LR_PCA90", {"model": "lr", "pca": 0.90}),
    ("SVM_C1", {"model": "svm", "C": 1.0}),
    ("SVM_C10", {"model": "svm", "C": 10.0}),
    ("RandomForest", {"model": "rf"}),
    ("MLP_64_32", {"model": "mlp"}),
]


# ---------------------------------------------------------------------------
# 1. Tải dữ liệu và làm sạch
# ---------------------------------------------------------------------------
def _read_excel_from_zip(zip_bytes):
    """Giải nén file ZIP trong bộ nhớ và đọc sheet 'E Comm' từ file Excel."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        excel_files = [name for name in zf.namelist() if name.endswith(".xlsx")]
        if len(excel_files) != 1:
            raise ValueError(f"Kỳ vọng đúng 1 file .xlsx trong ZIP, nhưng thấy: {excel_files}")
        excel_bytes = zf.read(excel_files[0])
        return pd.read_excel(io.BytesIO(excel_bytes), sheet_name="E Comm")


def download_data(data_dir):
    """Tải bộ dữ liệu từ Kaggle (dùng lại bản lưu sẵn nếu hợp lệ, thử lại tối đa 3 lần)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "dataset.zip"

    # Nếu đã có sẵn file dataset.zip hợp lệ trên máy thì đọc luôn để tiết kiệm thời gian
    if archive.exists():
        cached_bytes = archive.read_bytes()
        try:
            raw_df = _read_excel_from_zip(cached_bytes)
            sha256 = hashlib.sha256(cached_bytes).hexdigest()
            return raw_df, sha256
        except (zipfile.BadZipFile, ValueError, KeyError, EOFError):
            warnings.warn(
                "File dataset.zip lưu sẵn bị lỗi, đang tải lại bản mới...",
                UserWarning,
                stacklevel=2,
            )

    # Tải mới từ nguồn công khai Kaggle (thử tối đa 3 lần nếu mạng chập chờn)
    last_error = None
    retryable_http_codes = {408, 429, 500, 502, 503, 504}

    for attempt in range(3):
        try:
            req = urllib.request.Request(DOWNLOAD, headers={"User-Agent": "ML-Course/1.0"})
            with urllib.request.urlopen(req, timeout=120) as response:
                payload = response.read()
            raw_df = _read_excel_from_zip(payload)

            # Lưu qua file tạm rồi mới đổi tên để tránh tạo file hỏng nếu bị ngắt giữa chừng
            tmp_path = data_dir / f"dataset_{attempt}.tmp"
            try:
                tmp_path.write_bytes(payload)
                tmp_path.replace(archive)
            finally:
                tmp_path.unlink(missing_ok=True)

            sha256 = hashlib.sha256(payload).hexdigest()
            return raw_df, sha256

        except urllib.error.HTTPError as err:
            if err.code not in retryable_http_codes:
                raise
            last_error = err
        except (OSError, zipfile.BadZipFile, ValueError, KeyError, EOFError) as err:
            last_error = err

        if attempt < 2:
            time.sleep(2 * (attempt + 1))

    raise RuntimeError("Không thể tải dữ liệu hợp lệ từ Kaggle sau 3 lần thử.") from last_error


def prepare_data(raw):
    """Chuẩn hóa tên danh mục viết tắt và loại bỏ các dòng trùng lặp trước khi chia tập."""
    required_cols = {"CustomerID", "Churn", *CAT}
    if not required_cols.issubset(raw.columns):
        raise ValueError("Bộ dữ liệu thiếu các cột bắt buộc.")
    if raw["Churn"].isna().any() or set(raw["Churn"].unique()) != {0, 1}:
        raise ValueError("Cột nhãn Churn phải là nhị phân {0, 1} và không có giá trị thiếu.")

    df = raw.copy()

    # Gộp các cách viết tắt đồng nghĩa trong dữ liệu gốc về cùng một tên chuẩn
    aliases = {
        "PreferredLoginDevice": {"Phone": "Mobile Phone"},
        "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
        "PreferedOrderCat": {"Mobile": "Mobile Phone"},
    }
    for col, mapping in aliases.items():
        df[col] = df[col].replace(mapping)

    # Kiểm tra trùng lặp dựa trên 18 biến đầu vào (không tính CustomerID và Churn)
    feature_cols = [c for c in df.columns if c not in ("CustomerID", "Churn")]

    # Nếu có các dòng giống hệt nhau về đầu vào nhưng nhãn Churn trái ngược nhau -> loại bỏ
    label_counts_per_group = df.groupby(feature_cols, dropna=False)["Churn"].transform("nunique")
    conflicting_mask = label_counts_per_group > 1

    df_clean = df.loc[~conflicting_mask].drop_duplicates(subset=feature_cols).copy()
    for col in CAT:
        df_clean[col] = df_clean[col].astype("object")

    raw_dups = int(raw.drop(columns="CustomerID").duplicated().sum())
    conflicting_removed = int(conflicting_mask.sum())
    duplicates_removed = int(len(raw) - conflicting_removed - len(df_clean))

    audit = {
        "raw_rows": len(raw),
        "clean_rows": len(df_clean),
        "raw_duplicates_without_id": raw_dups,
        "conflicting_rows_removed": conflicting_removed,
        "duplicate_rows_removed_after_normalization": duplicates_removed,
        "missing_cells": int(raw.isna().sum().sum()),
    }
    return df_clean, audit


# ---------------------------------------------------------------------------
# 2. Xây dựng Pipeline học máy có thể cấu hình
# ---------------------------------------------------------------------------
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
    """
    Tạo sklearn Pipeline khép kín gồm: Tiền xử lý -> PCA (tùy chọn) -> Mô hình phân loại.
    Mọi bước học tham số đều nằm trong Pipeline để tránh rò rỉ dữ liệu (data leakage).
    """
    numeric_cols = [col for col in X.columns if col not in CAT]

    # Chọn bộ chuẩn hóa thang đo cho biến số
    if scaler == "standard":
        scaler_step = StandardScaler()
    elif scaler == "minmax":
        scaler_step = MinMaxScaler(feature_range=feature_range)
    else:
        raise ValueError(f"Scaler không hợp lệ: {scaler}")

    # Nhánh biến số: điền khuyết (thêm cột đánh dấu ô từng bị thiếu) + chuẩn hóa
    numeric_transformer = Pipeline(
        [
            ("impute", SimpleImputer(strategy=imputer, add_indicator=True)),
            ("scale", scaler_step),
        ]
    )

    # Nhánh biến phân loại: điền nhãn xuất hiện nhiều nhất + mã hóa One-Hot
    categorical_transformer = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_transformer, numeric_cols),
            ("categorical", categorical_transformer, CAT),
        ]
    )

    # Tùy chọn giảm số chiều bằng PCA
    pca_step = "passthrough" if pca is None else PCA(n_components=pca, svd_solver="full")

    # Khởi tạo các thuật toán phân loại
    models = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "lr": LogisticRegression(
            C=C,
            class_weight=class_weight,
            max_iter=2000,
            random_state=SEED,
        ),
        "svm": SVC(
            C=C,
            class_weight=class_weight,
            kernel="rbf",
            random_state=SEED,
        ),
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

    if model not in models:
        raise ValueError(f"Mô hình không hợp lệ: {model}")

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("pca", pca_step),
            ("model", models[model]),
        ]
    )


# ---------------------------------------------------------------------------
# 3. Khám phá dữ liệu (EDA) và xuất biểu đồ phục vụ báo cáo LaTeX
# ---------------------------------------------------------------------------
def eda(raw, train, out):
    """Tính thống kê EDA và xuất các hình ảnh .png vào thư mục reports/tabular/."""
    raw.isna().sum().rename("missing").to_csv(out / "missing.csv")
    train.describe(include="all").to_csv(out / "train_descriptive.csv")

    # Hình 1: Phân bố nhãn Churn và tỷ lệ thiếu dữ liệu ở các cột
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    raw["Churn"].value_counts().sort_index().plot.bar(
        ax=axes[0], color=["#287a96", "#dd8946"], rot=0
    )
    axes[0].set(
        title="Phân bố nhãn trên dữ liệu gốc",
        xlabel="Churn (0: Ở lại, 1: Rời bỏ)",
        ylabel="Số khách hàng",
    )

    missing_pct = raw.isna().mean() * 100
    missing_pct[missing_pct > 0].sort_values().plot.barh(ax=axes[1], color="#287a96")
    axes[1].set(title="Tỷ lệ giá trị thiếu theo cột", xlabel="% số dòng bị thiếu")
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=150)
    plt.close(fig)

    # Hình 2: Phân phối các biến số trên tập train + thống kê ngoại lai 1.5 IQR
    num_train = train.drop(columns=["CustomerID", "Churn"]).select_dtypes(include="number")
    num_train.hist(figsize=(13, 10), bins=25, color="#3b82a6", edgecolor="white")
    plt.tight_layout()
    plt.savefig(out / "distributions.png", dpi=140)
    plt.close("all")

    q1 = num_train.quantile(0.25)
    q3 = num_train.quantile(0.75)
    iqr = q3 - q1
    outliers = ((num_train < q1 - 1.5 * iqr) | (num_train > q3 + 1.5 * iqr)).sum()
    outliers.rename("outliers").to_csv(out / "iqr_outliers.csv")

    # Hình 3: Tương quan Pearson giữa các biến số trên tập train
    corr = train.drop(columns="CustomerID").select_dtypes(include="number").corr()
    corr.to_csv(out / "correlation.csv")

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    ax.set_title("Ma trận tương quan Pearson trên tập train")
    fig.colorbar(im, ax=ax, shrink=0.82)
    fig.tight_layout()
    fig.savefig(out / "correlation.png", dpi=150)
    plt.close(fig)

    # Thống kê từng biến danh mục và vẽ biểu đồ tỷ lệ rời bỏ của 4 biến tiêu biểu
    for col in CAT:
        summary = train.groupby(col, dropna=False)["Churn"].agg(["size", "mean"])
        summary.to_csv(out / f"category_{col}.csv")

    featured_cats = [
        ("Complain", "Khiếu nại (Complain)"),
        ("MaritalStatus", "Tình trạng hôn nhân"),
        ("PreferedOrderCat", "Nhóm hàng ưa thích"),
        ("CityTier", "Cấp đô thị (CityTier)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (col, title) in zip(axes.ravel(), featured_cats):
        rates = (train.groupby(col)["Churn"].mean() * 100).sort_values()
        rates.plot.barh(ax=ax, color="#dd8946")
        ax.set(title=title, xlabel="Tỷ lệ rời bỏ (%)", ylabel="")
        ax.set_xlim(0, max(38, rates.max() * 1.15))
    fig.tight_layout()
    fig.savefig(out / "categorical_churn.png", dpi=150)
    plt.close(fig)


def _save_result_charts(cv_df, importance_df, mlp_model, out):
    """Lưu các biểu đồ kết quả huấn luyện (CV F1, Feature Importance, MLP Loss)."""
    # Biểu đồ so sánh F1 trung bình qua 3-Fold CV giữa các cấu hình
    plot_cv = cv_df.loc[cv_df["model"] != "Dummy"].sort_values("cv_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    colors = ["#2a9d8f" if m == plot_cv.iloc[-1]["model"] else "#457b9d" for m in plot_cv["model"]]
    ax.barh(
        plot_cv["model"],
        plot_cv["cv_f1"],
        xerr=plot_cv["cv_f1_std"],
        color=colors,
        capsize=3,
    )
    ax.set(
        title="So sánh F1-score qua 3-Fold Cross-Validation (tập train)",
        xlabel="CV F1-score (kèm độ lệch chuẩn giữa 3 fold)",
        xlim=(0.45, 0.88),
    )
    fig.tight_layout()
    fig.savefig(out / "cv_comparison.png", dpi=150)
    plt.close(fig)

    # Biểu đồ Top 10 biến quan trọng nhất theo Permutation Importance trên tập test
    top_imp = importance_df.head(10).sort_values("mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(top_imp["feature"], top_imp["mean"], xerr=top_imp["std"], color="#287a96", capsize=3)
    ax.set(
        title="Top 10 biến ảnh hưởng lớn nhất (Permutation Importance trên tập test)",
        xlabel="Mức giảm F1 trung bình khi xáo trộn giá trị của biến",
    )
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Đường cong hàm mất mát (training loss) của mạng MLP
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(mlp_model.loss_curve_, color="#1d3557", linewidth=1.8)
    ax.set(xlabel="Epoch", ylabel="Training loss", title="Đường cong hội tụ của MLP (64, 32)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "mlp_loss.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Đánh giá chỉ số và điều phối toàn bộ quy trình thực nghiệm
# ---------------------------------------------------------------------------
def scores(y_true, y_pred, y_score):
    """Tính đầy đủ các chỉ số đánh giá cho bài toán phân loại mất cân bằng lớp."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "average_precision": average_precision_score(y_true, y_score),
    }


def run_tabular_pipeline(data_dir="data/tabular", output_dir=None):
    """Chạy toàn bộ quy trình Bài 1: tải dữ liệu, EDA, CV, đánh giá test và lưu file .npy."""
    root = Path(output_dir) if output_dir is not None else Path(data_dir).parent
    out = root / "reports" / "tabular"
    features_dir = root / "features" / "tabular"
    out.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    # Bước 1: Tải và làm sạch dữ liệu
    raw, digest = download_data(data_dir)
    df, audit = prepare_data(raw)

    # Bước 2: Chia train/test theo tỷ lệ 80/20 có phân tầng theo nhãn Churn
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["Churn"])
    X_train = train.drop(columns=["CustomerID", "Churn"])
    y_train = train["Churn"]
    X_test = test.drop(columns=["CustomerID", "Churn"])
    y_test = test["Churn"]

    # Lưu thông tin kiểm toán dữ liệu và danh sách ID từng tập
    audit.update(
        {
            "train_rows": len(train),
            "test_rows": len(test),
            "sha256": digest,
            "train_churn_rate": float(y_train.mean()),
            "test_churn_rate": float(y_test.mean()),
        }
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    split_df = pd.concat(
        [
            train[["CustomerID"]].assign(split="train"),
            test[["CustomerID"]].assign(split="test"),
        ]
    )
    split_df.to_csv(out / "split.csv", index=False)

    # Bước 3: Chạy EDA và xuất biểu đồ
    eda(raw, train, out)

    # Bước 4: Đánh giá 10 cấu hình bằng Stratified 3-Fold Cross-Validation trên tập train
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    cv_rows = []
    pipelines = {}

    for name, config in CONFIGS:
        print(f"Đang chạy Cross-Validation: {name}", flush=True)
        pipe = make_pipeline(X_train, **config)
        start = time.perf_counter()

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ConvergenceWarning)
            cv_res = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                n_jobs=1,
                scoring={"f1": "f1", "ap": "average_precision", "auc": "roc_auc"},
                error_score="raise",
            )

        num_conv_warnings = sum(issubclass(w.category, ConvergenceWarning) for w in caught_warnings)
        cv_rows.append(
            {
                "model": name,
                "cv_f1": cv_res["test_f1"].mean(),
                "cv_f1_std": cv_res["test_f1"].std(),
                "cv_ap": cv_res["test_ap"].mean(),
                "cv_auc": cv_res["test_auc"].mean(),
                "seconds": time.perf_counter() - start,
                "convergence_warnings": num_conv_warnings,
                "config": json.dumps(config),
            }
        )
        pipelines[name] = pipe

    cv_results = pd.DataFrame(cv_rows).sort_values("cv_f1", ascending=False)
    cv_results.to_csv(out / "cross_validation.csv", index=False)

    # Chọn mô hình học máy truyền thống có F1 CV cao nhất (không tính Dummy và MLP)
    traditional_candidates = cv_results.loc[~cv_results["model"].isin(["Dummy", "MLP_64_32"])]
    winner = traditional_candidates.iloc[0]["model"]

    # Bước 5: Huấn luyện lại trên toàn bộ tập train và đánh giá 1 lần trên tập test giữ riêng
    test_rows = []
    fitted_models = {}

    for name in [winner, "MLP_64_32", "Dummy"]:
        model = clone(pipelines[name])
        start = time.perf_counter()

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        else:
            y_score = model.decision_function(X_test)

        num_conv_warnings = sum(issubclass(w.category, ConvergenceWarning) for w in caught_warnings)
        test_rows.append(
            {
                "model": name,
                **scores(y_test, y_pred, y_score),
                "fit_seconds": time.perf_counter() - start,
                "convergence_warnings": num_conv_warnings,
            }
        )

        # Lưu chi tiết dự đoán và vẽ Confusion Matrix
        pred_df = pd.DataFrame(
            {
                "CustomerID": test["CustomerID"],
                "actual": y_test,
                "prediction": y_pred,
                "score": y_score,
            }
        )
        pred_df.to_csv(out / f"predictions_{name}.csv", index=False)

        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
        ax.set_title(f"Confusion Matrix: {name}")
        fig.tight_layout()
        fig.savefig(out / f"confusion_{name}.png", dpi=150)
        plt.close(fig)

        fitted_models[name] = model

    test_results = pd.DataFrame(test_rows)
    test_results.to_csv(out / "test_results.csv", index=False)

    # Bước 6: Trích xuất và lưu đặc trưng đã qua tiền xử lý ra file .npy
    feature_transformer = fitted_models[winner][:-1]
    splits_to_save = [
        ("train", X_train, y_train, train["CustomerID"]),
        ("test", X_test, y_test, test["CustomerID"]),
    ]
    for split_name, X_part, y_part, ids_part in splits_to_save:
        transformed = feature_transformer.transform(X_part).astype("float32")
        if not np.isfinite(transformed).all():
            raise ValueError(f"Đặc trưng {split_name} chứa giá trị NaN hoặc vô cực.")
        np.save(features_dir / f"X_{split_name}.npy", transformed)
        np.save(features_dir / f"y_{split_name}.npy", y_part.to_numpy())
        np.save(features_dir / f"customer_ids_{split_name}.npy", ids_part.to_numpy())

    metadata = {
        "model": winner,
        "columns": feature_transformer.get_feature_names_out().tolist(),
        "fit_on": "train only",
        "source": SOURCE,
        "sha256": digest,
        "seed": SEED,
    }
    (features_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Bước 7: Tính mức độ quan trọng của biến (Permutation Importance) và lưu biểu đồ tổng hợp
    perm_imp = permutation_importance(
        fitted_models[winner], X_test, y_test, scoring="f1", n_repeats=5, random_state=SEED
    )
    importance_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "mean": perm_imp.importances_mean,
            "std": perm_imp.importances_std,
        }
    ).sort_values("mean", ascending=False)
    importance_df.to_csv(out / "importance.csv", index=False)

    mlp_step = fitted_models["MLP_64_32"].named_steps["model"]
    _save_result_charts(cv_results, importance_df, mlp_step, out)

    versions = {
        pkg: importlib.metadata.version(pkg)
        for pkg in ["numpy", "pandas", "scikit-learn", "matplotlib", "openpyxl"]
    }
    (out / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")

    print("\n--- KẾT QUẢ TRÊN TẬP TEST ---")
    print(test_results.to_string(index=False), flush=True)
    return {
        "audit": audit,
        "cv": cv_results,
        "test": test_results,
        "winner": winner,
        "output": out,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Chạy thực nghiệm Bài 1 (Dữ liệu dạng bảng).")
    parser.add_argument("--data-dir", default="data/tabular")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    run_tabular_pipeline(args.data_dir, args.output_dir)
