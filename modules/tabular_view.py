"""Các hàm hiển thị gọn gàng cho Notebook Bài 1 và đóng gói hình ảnh / kết quả xuất ra."""

import zipfile
from pathlib import Path

import pandas as pd
from IPython.display import FileLink, Image, Markdown, display


def show_data(root):
    """Tải dữ liệu, kiểm tra làm sạch và hiển thị bảng tổng quan cùng 5 dòng mẫu."""
    from .tabular_experiments import download_data, prepare_data

    raw, _ = download_data(Path(root) / "data/tabular")
    _, audit = prepare_data(raw)

    display(Markdown("### Tổng quan dữ liệu và kết quả làm sạch"))
    labels = {
        "raw_rows": "Số dòng dữ liệu gốc",
        "clean_rows": "Số dòng sau khi làm sạch",
        "missing_cells": "Tổng số ô bị thiếu giá trị",
        "raw_duplicates_without_id": "Số dòng trùng lặp (khi bỏ CustomerID)",
        "conflicting_rows_removed": "Số dòng mâu thuẫn nhãn đã loại",
        "duplicate_rows_removed_after_normalization": "Số dòng trùng đã loại sau chuẩn hóa tên",
    }
    summary_df = pd.DataFrame(
        [(labels[k], audit[k]) for k in labels],
        columns=["Thông tin kiểm tra", "Giá trị"],
    )
    display(summary_df)

    display(Markdown("### 5 dòng đầu tiên của dữ liệu gốc"))
    display(raw.head())
    return audit


def show_eda(root):
    """Hiển thị các biểu đồ EDA đã lưu trong thư mục reports/tabular/."""
    out = Path(root) / "reports/tabular"
    charts = [
        ("1. Phân bố nhãn và tỷ lệ dữ liệu thiếu", "overview.png"),
        ("2. Phân phối các biến số trên tập train", "distributions.png"),
        ("3. Tỷ lệ rời bỏ theo các biến phân loại tiêu biểu", "categorical_churn.png"),
        ("4. Ma trận tương quan Pearson trên tập train", "correlation.png"),
    ]
    for title, filename in charts:
        path = out / filename
        if path.exists():
            display(Markdown(f"### {title}"))
            display(Image(filename=str(path), width=880))


def show_results(root):
    """Hiển thị bảng kết quả Cross-Validation, kết quả Test và các biểu đồ đánh giá."""
    out = Path(root) / "reports/tabular"
    cv = pd.read_csv(out / "cross_validation.csv")
    test = pd.read_csv(out / "test_results.csv")

    display(Markdown("### Kết quả 3-Fold Cross-Validation (chỉ dùng tập train)"))
    display(cv[["model", "cv_f1", "cv_f1_std", "cv_ap", "cv_auc"]].round(4))

    if (out / "cv_comparison.png").exists():
        display(Image(filename=str(out / "cv_comparison.png"), width=760))

    display(Markdown("### Kết quả đánh giá cuối cùng trên tập test độc lập"))
    display(
        test[
            ["model", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]
        ].round(4)
    )

    winner = test.iloc[0]["model"]
    for filename in [
        f"confusion_{winner}.png",
        "confusion_MLP_64_32.png",
        "feature_importance.png",
        "mlp_loss.png",
    ]:
        path = out / filename
        if path.exists():
            width = 480 if filename.startswith("confusion_") else 720
            display(Image(filename=str(path), width=width))


def export_results(root):
    """Đóng gói toàn bộ hình ảnh (.png), bảng số liệu (.csv) và đặc trưng (.npy) thành file ZIP."""
    root = Path(root)
    archive = root / "bai1_outputs.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in ["reports/tabular", "features/tabular"]:
            for path in sorted((root / folder).rglob("*")):
                # Chỉ đóng gói hình ảnh, số liệu CSV/JSON và file .npy (không gộp thư mục con latex)
                if path.is_file() and "latex" not in path.parts:
                    zf.write(path, path.relative_to(root))

    display(Markdown("### Đã đóng gói hình ảnh, bảng số liệu và file đặc trưng (.npy)"))
    display(FileLink(str(archive)))
    return archive
