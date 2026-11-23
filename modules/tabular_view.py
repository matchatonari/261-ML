"""Small, readable notebook views; computation lives in the other modules."""

import zipfile
from pathlib import Path

import pandas as pd
from IPython.display import FileLink, Image, Markdown, display


def show_data(root):
    from .tabular_experiments import download_data, prepare_data

    raw, _ = download_data(Path(root) / "data/tabular")
    clean, audit = prepare_data(raw)
    display(Markdown("### Tổng quan dữ liệu"))
    labels = {
        "raw_rows": "Số dòng gốc",
        "clean_rows": "Số dòng sau làm sạch",
        "missing_cells": "Số ô thiếu",
        "raw_duplicates_without_id": "Dòng trùng (bỏ ID)",
        "conflicting_rows_removed": "Dòng có nhãn mâu thuẫn đã bỏ",
        "duplicate_rows_removed_after_normalization": "Dòng trùng đã bỏ sau chuẩn hóa",
    }
    display(
        pd.DataFrame([(labels[k], v) for k, v in audit.items()], columns=["Thông tin", "Giá trị"])
    )
    display(Markdown("### Năm dòng mẫu · dữ liệu gốc"))
    display(raw.head())
    return audit


def show_eda(root):
    out = Path(root) / "reports/tabular"
    for title, filename in [
        ("Phân bố nhãn và dữ liệu thiếu", "overview.png"),
        ("Phân phối biến trên tập train", "distributions.png"),
        ("Tương quan trên tập train", "correlation.png"),
    ]:
        display(Markdown("### " + title))
        display(Image(filename=str(out / filename), width=900))


def show_results(root):
    out = Path(root) / "reports/tabular"
    cv = pd.read_csv(out / "cross_validation.csv")
    test = pd.read_csv(out / "test_results.csv")
    display(Markdown("### So sánh cross-validation · chỉ dùng tập train"))
    display(cv[["model", "cv_f1", "cv_f1_std", "cv_ap", "cv_auc"]].round(3))
    display(Markdown("### Đánh giá cuối · tập test giữ riêng"))
    display(test[["model", "precision", "recall", "f1", "accuracy"]].round(3))
    display(
        Markdown(
            "**F1** cân bằng precision và recall cho lớp khách rời bỏ. "
            "**Recall** cho biết tỷ lệ khách rời bỏ được phát hiện. "
            "Mô hình truyền thống được chọn bằng CV, trước khi đánh giá test."
        )
    )
    for name in [
        f"confusion_{test.iloc[0]['model']}.png",
        "confusion_MLP_64_32.png",
        "mlp_loss.png",
    ]:
        display(Image(filename=str(out / name), width=600))


def export_results(root):
    from .tabular_report import build_report

    root = Path(root)
    report = build_report(root)
    archive = root / "bai1_outputs.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ["reports/tabular", "features/tabular"]:
            for path in sorted((root / folder).rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(root))
    display(Markdown("### Đã xuất báo cáo và kết quả"))
    display(FileLink(str(report)))
    display(FileLink(str(archive)))
    return archive
