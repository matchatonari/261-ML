"""Đồng bộ biểu đồ PNG và bảng số liệu LaTeX từ kết quả chạy của Bài 1."""

import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent


def main():
    img_dir = ROOT / "images"
    img_dir.mkdir(exist_ok=True)

    figure_names = (
        "overview",
        "distributions",
        "categorical_churn",
        "correlation",
        "cv_comparison",
        "mlp_loss",
        "confusion_RandomForest",
        "confusion_MLP_64_32",
        "feature_importance",
    )
    for name in figure_names:
        shutil.copy2(RESULTS / f"{name}.png", img_dir / f"{name}.png")

    tables = {
        "cross_validation": ["model", "cv_f1", "cv_f1_std", "cv_ap", "cv_auc"],
        "test_results": ["model", "accuracy", "precision", "recall", "f1"],
        "test_extended": ["model", "balanced_accuracy", "roc_auc", "average_precision"],
    }
    headers = {
        "cross_validation": "Cấu hình & CV F1 & SD F1 & AP & ROC-AUC",
        "test_results": "Mô hình & Accuracy & Precision & Recall & F1",
        "test_extended": "Mô hình & Balanced accuracy & ROC-AUC & AP",
    }

    for name, columns in tables.items():
        source = "test_results" if name == "test_extended" else name
        with (RESULTS / f"{source}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))

        lines = []
        for row in rows:
            values = [
                r"\texttt{" + row[key].replace("_", r"\_") + "}"
                if key == "model"
                else f"{float(row[key]):.4f}"
                for key in columns
            ]
            lines.append(" & ".join(values) + r" \\")

        align = "l" + "r" * (len(columns) - 1)
        tex_table = (
            f"\\begin{{tabular}}{{{align}}}\\toprule\n"
            f"{headers[name]}\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n"
        )
        (ROOT / f"{name}.tex").write_text(tex_table, encoding="utf-8")

    # Bảng Top 6 biến quan trọng nhất theo Permutation Importance
    with (RESULTS / "importance.csv").open(encoding="utf-8", newline="") as stream:
        imp_rows = list(csv.DictReader(stream))[:6]

    imp_lines = [
        r"\texttt{"
        + r["feature"].replace("_", r"\_")
        + f"}} & {float(r['mean']):.4f} & {float(r['std']):.4f} \\\\"
        for r in imp_rows
    ]
    imp_tex = (
        "\\begin{tabular}{lrr}\\toprule\n"
        "Biến đầu vào & Mức giảm F1 trung bình & Độ lệch chuẩn\\\\\\midrule\n"
        + "\n".join(imp_lines)
        + "\n\\bottomrule\\end{tabular}\n"
    )
    (ROOT / "importance_top.tex").write_text(imp_tex, encoding="utf-8")

    print("Đã cập nhật toàn bộ hình ảnh trong images/ và các bảng .tex cho báo cáo LaTeX.")


if __name__ == "__main__":
    main()
