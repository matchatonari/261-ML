"""Sinh bảng so sánh kết quả Bài 2 (văn bản) cho báo cáo.

Nguồn: docs/results.md (các bảng kết quả đã chạy) -> reports/text/ket_qua_bai2.csv/.tex

Chạy:  python build_bai2_tables.py
"""

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "reports" / "text"
RESULTS.mkdir(parents=True, exist_ok=True)

# Kết quả chốt của pipeline hiện tại (modules/text_pipeline.py + notebooks/02_text.ipynb):
# TF-IDF trên văn bản đã làm sạch, DistilBERT embeddings trên văn bản gốc, Naive Bayes = ComplementNB.
ROWS = [
    ("TF-IDF", "Logistic Regression", 0.882756, 0.873129),
    ("TF-IDF", "LinearSVC", 0.882535, 0.878351),
    ("TF-IDF", "ComplementNB", 0.854493, 0.864270),
    ("DistilBERT-Embed", "Logistic Regression", 0.893133, 0.889136),
    ("DistilBERT-Embed", "LinearSVC", 0.891146, 0.888244),
    ("DistilBERT-Embed", "GaussianNB", 0.767278, 0.791083),
    ("End-to-End Fine-Tuned DistilBERT", "PyTorch Neural Net", 0.915875, 0.915975),
]


def main() -> None:
    csv_path = RESULTS / "ket_qua_bai2.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dac_trung", "mo_hinh", "accuracy", "f1_score"])
        for row in ROWS:
            writer.writerow(row)

    lines = []
    best_f1 = max(r[3] for r in ROWS)
    for feature, model, acc, f1 in ROWS:
        bold = r"\textbf{" if f1 == best_f1 else ""
        end = "}" if f1 == best_f1 else ""
        lines.append(
            f"\\texttt{{{feature.replace('_', chr(92) + '_')}}} & \\texttt{{{model.replace('_', chr(92) + '_')}}} & "
            f"{acc:.4f} & {bold}{f1:.4f}{end} \\\\"
        )

    tex = (
        "\\begin{tabularx}{\\linewidth}{Xlr>{\\raggedleft\\arraybackslash}p{2.2cm}}\\toprule\n"
        "Đặc trưng & Mô hình phân loại & Accuracy & F1-score\\\\\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\\end{tabularx}\n"
    )
    (RESULTS / "ket_qua_bai2.tex").write_text(tex, encoding="utf-8")
    print(f"wrote {csv_path} and ket_qua_bai2.tex")


if __name__ == "__main__":
    main()
