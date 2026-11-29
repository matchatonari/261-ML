"""Sinh báo cáo tổng hợp dạng DOCX (đề phòng yêu cầu nộp Word).

Yêu cầu: python-docx (chạy `uv run --with python-docx python build_bao_cao.py`).
Bố cục bám sát reports/final_latex/main.tex: bìa, mục tiêu, 3 bài học, tổng hợp, sản phẩm nộp,
bảng phân công và tài liệu tham khảo -- đủ các mục đề bài yêu cầu.
"""

from pathlib import Path

import build_bai2_tables  # noqa: F401  (giu phu thuoc ro rang)

ROOT = Path(__file__).resolve().parent
TAB = ROOT / "reports" / "tabular"
try:  # python-docx la tuy chon: chi can khi xuat DOCX
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt

    _DOCX_OK = True
except ImportError:  # pragma: no cover
    _DOCX_OK = False

globals()["_DOCX_OK"] = _DOCX_OK


def _add_table(doc, header, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    for i, text in enumerate(header):
        cell = table.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(text)
        run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
    if widths:
        for row in table.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return table


def _heading(doc, text, level=1):
    doc.add_heading(text, level=level)


def _para(doc, text, style=None):
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    p.add_run(text)
    return p


def build(members, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    # ------------------------------------------------------------- bìa
    for text, size, bold in [
        ("ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH", 13, True),
        ("TRƯỜNG ĐẠI HỌC BÁCH KHOA", 13, True),
        ("Khoa Khoa học và Kỹ thuật Máy tính", 12, False),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.bold = bold
        run.font.size = Pt(size)

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("BÁO CÁO BÀI TẬP LỚN\nMôn học: Học máy\nHọc kỳ I, năm học 2026–2027")
    run.bold = True
    run.font.size = Pt(18)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Dữ liệu dạng bảng – Văn bản – Ảnh").font.size = Pt(15)
    doc.add_paragraph()
    _para(doc, "GVHD: Trương Vĩnh Lân")
    _para(doc, "Nhóm: Nhóm 10")
    for m in members:
        line = f"{m['ten']} – MSSV: {m['mssv']} – {m['email']}"
        if m.get("ty_le"):
            line += f" – Đóng góp: {m['ty_le']}%"
        _para(doc, line, style="List Bullet")
    doc.add_page_break()

    # ------------------------------------------------------------- mục tiêu
    _heading(doc, "1. Giới thiệu chung và mục tiêu")
    _para(
        doc,
        "Bài tập lớn yêu cầu triển khai pipeline học máy truyền thống trên dữ liệu thực tế với đầy đủ các bước "
        "EDA, tiền xử lý, trích xuất đặc trưng, huấn luyện và đánh giá; phần mở rộng so sánh với học sâu được thực hiện "
        "để nhận điểm thưởng. Nhóm thực hiện cả ba chủ đề của đề bài: Bài 1 – dữ liệu dạng bảng (dự đoán khách hàng rời bỏ), "
        "Bài 2 – dữ liệu văn bản (dự đoán nhận xét có khuyến nghị), Bài 3 – dữ liệu ảnh (phân loại loại sản phẩm thời trang).",
    )
    for item in [
        "Áp dụng trọn vẹn quy trình học máy truyền thống, bảo đảm mọi bước học tham số chỉ fit trên tập huấn luyện.",
        "Thiết kế pipeline cấu hình được (điền khuyết, chuẩn hóa, mã hóa, giảm chiều, lựa chọn thuật toán).",
        "So sánh nhiều cấu hình, giải thích nguyên nhân chênh lệch, chọn chỉ số phù hợp dữ liệu mất cân bằng.",
        "Đối chiếu pipeline học sâu (MLP, DistilBERT, ResNet18) với pipeline truyền thống.",
        "Công bố mã nguồn, notebook Colab chạy Run all và báo cáo theo chuẩn khoa học.",
    ]:
        _para(doc, item, style="List Number")

    # ------------------------------------------------------------- bài 1
    _heading(doc, "2. Bài 1 – Dữ liệu dạng bảng")
    _para(
        doc,
        "Bộ dữ liệu E-commerce Customer Churn (5.630 dòng, 20 cột, 1.856 ô thiếu, 7 biến phân loại). Sau khi loại "
        "CustomerID và 557 dòng trùng lặp còn 5.073 dòng, chia stratified 80/20 (seed 42) thành 4.058 train và 1.015 test. "
        "Mọi bước học tham số nằm trong sklearn Pipeline và chỉ fit trên từng fold để tránh rò rỉ dữ liệu.",
    )
    _para(
        doc,
        "EDA: tỷ lệ rời bỏ 16,58% (mất cân bằng ~1:5) nên chọn F1 làm chỉ số chính. Nhóm từng khiếu nại rời bỏ 31,84% so với "
        "10,65%; khách độc thân 27,16% so với 11,31%. Tenure tương quan âm với nhãn (r = -0,345).",
    )
    for item in [
        "SimpleImputer (median/mean, add_indicator) + StandardScaler/MinMax; OneHotEncoder cho biến phân loại; PCA 95%/90% là tuỳ chọn.",
        "So sánh Logistic Regression, SVM RBF (C = 1,0 và 10,0), RandomForest (200 cây) bằng Stratified 3-Fold CV.",
        "PCA làm giảm F1 (0,5810 ở 95%, 0,5573 ở 90%); tăng C giúp SVM tăng F1 từ 0,6556 lên 0,7467; RandomForest dẫn đầu CV F1 0,7999.",
    ]:
        _para(doc, item, style="List Bullet")
    _para(doc, "Kết quả trên tập test:")
    rows = []
    with (TAB / "test_results.csv").open(encoding="utf-8") as fh:
        import csv

        for row in csv.DictReader(fh):
            rows.append(
                [row["model"], f'{float(row["accuracy"]):.4f}', f'{float(row["precision"]):.4f}',
                 f'{float(row["recall"]):.4f}', f'{float(row["f1"]):.4f}']
            )
    _add_table(doc, ["Mô hình", "Accuracy", "Precision", "Recall", "F1"], rows, [4, 2.5, 2.5, 2.5, 2.5])
    _para(
        doc,
        "RandomForest đạt F1 0,8807 và ROC-AUC 0,9840; MLP (64, 32) đạt F1 0,8655; Dummy tuy Accuracy 83,45% nhưng F1 = 0. "
        "Permutation Importance xếp Tenure (giảm 0,3651 F1) và Complain (0,1903) là hai biến mạnh nhất.",
    )

    # ------------------------------------------------------------- bài 2
    _heading(doc, "3. Bài 2 – Dữ liệu văn bản")
    _para(
        doc,
        "Dữ liệu Women's E-Commerce Clothing Reviews (23.486 nhận xét, nhãn Recommended IND). Pipeline trích hai loại đặc trưng: "
        "TF-IDF 3.000 chiều trên văn bản đã làm sạch (bỏ stopword, lemmatization) và vector [CLS] 768 chiều của DistilBERT trên "
        "văn bản gốc; lưu thành file .npy trong features/. Notebook 02_text.ipynb tự clone mã nguồn, cài thư viện và tải dữ liệu "
        "qua kagglehub nên chạy được Run all trên Colab.",
    )
    rows = [
        ["TF-IDF", "Logistic Regression", "0,8828", "0,8731"],
        ["TF-IDF", "LinearSVC", "0,8825", "0,8784"],
        ["TF-IDF", "ComplementNB", "0,8545", "0,8643"],
        ["DistilBERT-Embed", "Logistic Regression", "0,8931", "0,8891"],
        ["DistilBERT-Embed", "LinearSVC", "0,8911", "0,8882"],
        ["DistilBERT-Embed", "GaussianNB", "0,7673", "0,7911"],
        ["Fine-tuned DistilBERT (end-to-end)", "PyTorch Neural Net", "0,9159", "0,9160"],
    ]
    _add_table(doc, ["Đặc trưng", "Mô hình", "Accuracy", "F1-score"], rows, [6, 5, 2.5, 2.5])
    for item in [
        "Đặc trưng học sâu vượt TF-IDF ở mọi cặp mô hình: DistilBERT + Logistic Regression 0,8891 so với 0,8731.",
        "Fine-tune DistilBERT đầu cuối đạt Accuracy 0,9159 và F1 0,9160 – cao nhất.",
        "Naive Bayes rất nhạy với biểu diễn: ComplementNB đạt 0,8643 trên TF-IDF, GaussianNB chỉ 0,7911 trên vector DistilBERT.",
        "Lemmatization mạnh làm mất các dạng từ khác nhau (disappointed/disappointing) nên Naive Bayes mất 'bằng chứng xác suất độc lập'.",
    ]:
        _para(doc, item, style="List Bullet")

    # ------------------------------------------------------------- bài 3
    _heading(doc, "4. Bài 3 – Dữ liệu ảnh")
    _para(
        doc,
        "Dữ liệu Fashion Product Images (Small); chọn 10 nhãn articleType phổ biến nhất, chia train/val/test 70/15/15 có phân tầng. "
        "EDA kiểm tra số ảnh hợp lệ, kích thước, kênh màu, ảnh hỏng và phân phối nhãn. Trích đặc trưng 512 chiều từ ResNet18 "
        "pre-trained (bỏ lớp fc), lưu .npy trong features/image/; so sánh Logistic Regression, RandomForest, SVM trên đặc trưng đó, "
        "sau đó fine-tune ResNet18 đầu cuối với data augmentation.",
    )
    comparison = ROOT / "reports" / "image" / "image_model_comparison.csv"
    if comparison.exists():
        import csv

        rows = []
        with comparison.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rows.append([row["Nhóm phương pháp"], row["Mô hình"], row["Val Accuracy"], row["Test Accuracy"],
                             row["Test Macro F1"], row["Test Weighted F1"]])
        _add_table(doc, ["Nhóm", "Mô hình", "Val Acc", "Test Acc", "Macro F1", "Weighted F1"], rows)
    else:
        _para(doc, "[Bảng kết quả Bài 3 sẽ được điền tự động từ reports/image/image_model_comparison.csv sau khi chạy notebook 03_image.ipynb.]")

    # ------------------------------------------------------------- tổng hợp
    _heading(doc, "5. Tổng hợp, giới hạn và hướng phát triển")
    _add_table(
        doc,
        ["Bài", "Mô hình truyền thống / học sâu", "Chỉ số chính"],
        [
            ["Bài 1 (bảng)", "RandomForest / MLP (64, 32)", "F1 0,8807 / 0,8655"],
            ["Bài 2 (văn bản)", "TF-IDF + LinearSVC / fine-tune DistilBERT", "F1 0,8784 / 0,9160"],
            ["Bài 3 (ảnh)", "ResNet18 features + SVM/RF / fine-tune ResNet18", "xem bảng Bài 3"],
        ],
    )
    _para(
        doc,
        "Giới hạn: kết quả đo trên một lần chia tập cố định; dữ liệu bảng chưa có mốc thời gian; fine-tune trên Colab CPU bị giới hạn epoch. "
        "Hướng phát triển: thêm validation riêng để chỉnh ngưỡng quyết định, dùng repeated CV báo cáo khoảng tin cậy, thử PCA/t-SNE cho đặc trưng ảnh.",
    )

    # ------------------------------------------------------------- sản phẩm nộp
    _heading(doc, "6. Sản phẩm nộp, cách tái lập")
    _add_table(
        doc,
        ["Đường dẫn", "Nội dung"],
        [
            ["notebooks/", "01_tabular.ipynb, 02_text.ipynb, 03_image.ipynb – chạy Run all trên Colab"],
            ["modules/", "tabular_experiments.py, tabular_view.py, text_pipeline.py, image_pipeline.py"],
            ["features/", "Đặc trưng .npy cho bảng, văn bản và ảnh"],
            ["reports/", "Hình ảnh, bảng số liệu và mã LaTeX của từng bài"],
            ["docs/", "Hướng dẫn chạy, biên bản kiểm chứng, kết quả thô"],
        ],
        [4, 12],
    )
    _para(
        doc,
        "Colab: mở từng notebook, chọn Runtime → Run all (tự clone mã nguồn công khai, cài requirements và tải dữ liệu Kaggle, "
        "không mount Google Drive). Máy cá nhân: pip install -r requirements.txt rồi chạy notebook. "
        "Kho mã nguồn: https://github.com/matchatonari/261-ML",
    )

    # ------------------------------------------------------------- phân công
    _heading(doc, "7. Phân công công việc và tỉ lệ đóng góp")
    rows = [
        [f"{m['ten']} – {m['mssv']}", "\n".join(f"• {v}" for v in m["viec"]),
         f"{m['ty_le']}%" if m.get("ty_le") else "(cần điền)"]
        for m in members
    ]
    _add_table(doc, ["Thành viên – MSSV", "Công việc thực hiện", "Đóng góp"], rows, [4.5, 9, 2.5])
    total = sum(m["ty_le"] or 0 for m in members)
    _para(doc, f"Tổng tỉ lệ đóng góp: {total}%.")

    # ------------------------------------------------------------- tham khảo
    _heading(doc, "8. Tài liệu tham khảo")
    for item in [
        "Đề bài Bài tập lớn môn học Học máy (MLAssignment_VNv2.pdf), Khoa KH&KT Máy tính, Trường ĐH Bách Khoa – ĐHQG-HCM.",
        "Kaggle: E-commerce Customer Churn Analysis and Prediction (ankitverma2010).",
        "Kaggle: Women's E-Commerce Clothing Reviews (nicapotato).",
        "Kaggle: Fashion Product Images (Small) (paramaggarwal).",
        "Scikit-learn: Pipeline and Composite Estimators, Model Evaluation. Hugging Face: DistilBERT. PyTorch/Torchvision: ResNet.",
    ]:
        _para(doc, item, style="List Number")

    doc.save(output)
    print("wrote", output)
