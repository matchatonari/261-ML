"""Sinh bảng kết quả Bài 3 (ảnh) từ reports/image/image_model_comparison.csv (nếu có).

Notebook notebooks/03_image.ipynb ghi reports/image/image_model_comparison.csv khi chạy xong.
Nếu chưa có file (chưa chạy lại trên Colab), script báo và giữ nguyên bảng cũ.

Chạy:  python build_bai3_tables.py
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "reports" / "image"


def esc(text: str) -> str:
    return text.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def main() -> None:
    source = RESULTS / "image_model_comparison.csv"
    if not source.exists():
        print(f"missing {source}; run notebooks/03_image.ipynb on Colab first, then rerun this script")
        return

    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    best = max(float(r["Test Accuracy"]) for r in rows)
    lines = []
    for row in rows:
        acc = float(row["Test Accuracy"])
        bold = r"\textbf{" if acc == best else ""
        end = "}" if acc == best else ""
        lines.append(
            f"{esc(row['Nhóm phương pháp'])} & \\texttt{{{esc(row['Mô hình'])}}} & "
            f"{float(row['Val Accuracy']):.4f} & {bold}{acc:.4f}{end} & "
            f"{float(row['Test Macro F1']):.4f} & {float(row['Test Weighted F1']):.4f} \\\\"
        )

    tex = (
        "\\begin{tabularx}{\\linewidth}{Xlrrrr}\\toprule\n"
        "Nhóm phương pháp & Mô hình & Val Acc & Test Acc & Macro F1 & Weighted F1\\\\\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\\end{tabularx}\n"
    )
    output = RESULTS / "ket_qua_bai3.tex"
    output.write_text(tex, encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
