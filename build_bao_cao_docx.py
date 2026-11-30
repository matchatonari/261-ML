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
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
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


def _page_border(doc) -> None:
    """Khung viền quanh trang, giống bìa mẫu QLDA."""
    for section in doc.sections:
        sect_pr = section._sectPr
        borders = OxmlElement("w:pgBorders")
        borders.set(qn("w:offsetFrom"), "page")
        for edge in ("top", "left", "bottom", "right"):
            node = OxmlElement(f"w:{edge}")
            node.set(qn("w:val"), "single")
            node.set(qn("w:sz"), "12")
            node.set(qn("w:space"), "24")
            node.set(qn("w:color"), "000000")
            borders.append(node)
        sect_pr.append(borders)


def _center(doc, text, size=12, bold=False, italic=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    return p


def build(members, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    _page_border(doc)

    # ------------------------------------------------------------- bìa (mẫu QLDA)
    for text in [
        "ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH",
        "TRƯỜNG ĐẠI HỌC BÁCH KHOA",
        "KHOA KHOA HỌC VÀ KỸ THUẬT MÁY TÍNH",
    ]:
        _center(doc, text, size=13, bold=True)
    doc.add_paragraph()

    logo = ROOT / "reports" / "final_latex" / "images" / "bk_logo.png"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if logo.exists():
        p.add_run().add_picture(str(logo), width=Cm(3.2))
    doc.add_paragraph()

    _center(doc, "BÁO CÁO BÀI TẬP LỚN", size=18, bold=True)
    _center(
        doc,
        "XÂY DỰNG PIPELINE HỌC MÁY TRUYỀN THỐNG\nVÀ HỌC SÂU CHO DỮ LIỆU BẢNG, VĂN BẢN\nVÀ HÌNH ẢNH",
        size=14,
        bold=True,
    )
    _center(
        doc,
        "E-commerce Customer Churn · Women's E-Commerce Reviews · Fashion Product Images",
        size=11,
        italic=True,
    )
    doc.add_paragraph()
    _center(doc, "THỰC HIỆN: NHÓM 10 – HK261", size=12, bold=True)
    _center(doc, "GVHD: TS. Trương Vĩnh Lân", size=12, bold=True)
    doc.add_paragraph()

    rows = [[str(i), m["ten"], m["mssv"]] for i, m in enumerate(members, 1)]
    _add_table(doc, ["STT", "Họ và tên", "Mã số sinh viên"], rows, [2, 7, 4])
    for row in doc.tables[-1].rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for _ in range(3):
        doc.add_paragraph()
    _center(doc, "Tháng 11 - 2026", size=12, bold=True)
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
    _heading(doc, "4.1. Bài toán, bối cảnh và mục tiêu", level=2)
    _para(
        doc,
        "Bài toán tự động nhận diện và phân loại sản phẩm thời trang từ ảnh trên bộ dữ liệu Fashion Product Images (Small). "
        "Mục tiêu là xây dựng quy trình xử lý ảnh chuẩn hóa, có thể tái lập, và so sánh hai hướng tiếp cận: (1) học máy truyền thống "
        "trên đặc trưng ResNet18 đóng băng (Logistic Regression, Random Forest, SVM); (2) fine-tune toàn bộ ResNet18. Tiêu chí so sánh gồm "
        "Val/Test Accuracy, Macro F1, Weighted F1, thời gian huấn luyện và tốc độ suy luận.",
    )
    _heading(doc, "4.2. Khám phá và tiền xử lý dữ liệu (EDA & Preprocessing)", level=2)
    _para(
        doc,
        "EDA đọc styles.csv và đối chiếu với tệp ảnh: 44.424 bản ghi; 5 bản ghi thiếu ảnh, 0 ảnh hỏng; 44.419 ảnh hợp lệ. "
        "44.396 ảnh (99,95%) có kích thước chuẩn 60×80 px; 43.988 ảnh RGB và 431 ảnh grayscale. Nhóm lọc Top 10 lớp articleType phổ biến nhất, "
        "thu được 25.465 mẫu; chia stratified 70/15/15 thành 17.825 train, 3.820 validation và 3.820 test.",
    )
    _add_table(
        doc,
        ["Mã nhãn", "Tên lớp (articleType)", "Số lượng ảnh", "Tỷ lệ (%)"],
        [
            ["0", "Casual Shoes", "2.845", "11,17"],
            ["1", "Handbags", "1.759", "6,91"],
            ["2", "Heels", "1.323", "5,20"],
            ["3", "Kurtas", "1.844", "7,24"],
            ["4", "Shirts", "3.215", "12,63"],
            ["5", "Sports Shoes", "2.036", "8,00"],
            ["6", "Sunglasses", "1.073", "4,21"],
            ["7", "Tops", "1.762", "6,92"],
            ["8", "Tshirts", "7.066", "27,75"],
            ["9", "Watches", "2.542", "9,98"],
            ["Tổng", "10 lớp sản phẩm", "25.465", "100,00"],
        ],
        [2, 7, 3.5, 3],
    )
    _para(
        doc,
        "Tiền xử lý: chuyển toàn bộ ảnh (kể cả 431 ảnh grayscale) sang RGB; resize 224×224; đưa điểm ảnh về [0,1] và chuẩn hóa ImageNet "
        "μ = [0,485; 0,456; 0,406], σ = [0,229; 0,224; 0,225]. Nhánh học sâu dùng thêm augmentation: lật ngang p = 0,5, xoay ±10°, đổi sáng/tương phản nhẹ.",
    )
    _heading(doc, "4.3. Thiết kế thực nghiệm và phương pháp huấn luyện", level=2)
    _para(
        doc,
        "Toàn bộ thực nghiệm dùng SEED = 42. Nhóm truyền thống: ResNet18 tiền huấn luyện ImageNet, thay fc bằng nn.Identity() để lấy vector 512 chiều "
        "(trích 25.465 ảnh mất khoảng 106,1 giây trên GPU), chuẩn hóa StandardScaler rồi huấn luyện Logistic Regression (max_iter=1000, C=1,0), "
        "Random Forest (200 cây) và SVM RBF (C=2,0). Nhóm học sâu: thay tầng cuối bằng tầng tuyến tính 10 lớp, fine-tune toàn bộ 8 epoch "
        "(Dropout 0,3; AdamW; ReduceLROnPlateau).",
    )
    _para(
        doc,
        "Diễn biến hội tụ: Epoch 1 đạt Train Loss 0,3164 (Acc 88,57%) và Val Acc 89,76%; Epoch 4 đạt Train Loss 0,1227 (Acc 95,34%) và Val Acc 94,37%; "
        "Epoch 7 đạt đỉnh Val Acc 95,18% (Train Loss 0,0857); Epoch 8 Train Loss giảm còn 0,0776 nhưng Val Loss tăng lên 0,1649 (Val Acc 93,87%) "
        "— dấu hiệu quá khớp, nên trọng số tại Epoch 7 được chọn.",
    )
    _heading(doc, "4.4. Kết quả thực nghiệm và đánh giá so sánh", level=2)
    _add_table(
        doc,
        ["Nhóm phương pháp", "Mô hình", "Val Acc", "Test Acc", "Macro F1", "Weighted F1", "Train (s)", "Infer (s)"],
        [
            ["Truyền thống (ResNet18-Embed)", "Logistic Regression", "0,9060", "0,9060", "0,9034", "0,9061", "13,78", "0,017"],
            ["Truyền thống (ResNet18-Embed)", "Random Forest (200 cây)", "0,8984", "0,8976", "0,8921", "0,8940", "44,39", "0,087"],
            ["Truyền thống (ResNet18-Embed)", "SVM (RBF Kernel)", "0,9309", "0,9309", "0,9277", "0,9303", "18,29", "12,556"],
            ["Học sâu (End-to-End)", "Fine-tuned ResNet18 (tốt nhất Epoch 7)", "0,9518", "chờ đánh giá", "—", "—", "1.137,00", "—"],
        ],
    )
    _para(
        doc,
        "Ghi chú: với nhóm truyền thống, Train Time là thời gian khớp mô hình trên ma trận đặc trưng đã trích xuất; nếu tính từ ảnh thô cần cộng thêm 106,1 giây.",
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
        _para(doc, "[Bảng so sánh tự động sẽ được điền từ reports/image/image_model_comparison.csv sau khi chạy lại notebook 03_image.ipynb.]")

    _heading(doc, "4.5. Phân tích và nhận xét chuyên sâu", level=2)
    for item in [
        "Hiệu quả của đặc trưng học sâu kết hợp học máy cổ điển: chỉ với vector 512 chiều từ ResNet18 đóng băng, cả ba mô hình truyền thống đạt Test Accuracy 89,76%–93,09%, cho thấy đặc trưng thị giác cấp trung/cao có khả năng chuyển giao tốt sang miền thời trang.",
        "So sánh nội bộ nhóm truyền thống: SVM RBF dẫn đầu (Test Acc 93,09%, Macro F1 0,9277), cao hơn Logistic Regression 2,49 điểm và Random Forest 3,33 điểm nhờ biên phân tách phi tuyến; đổi lại suy luận SVM mất 12,556 giây, chậm khoảng 738 lần so với Logistic Regression (0,017 giây).",
        "Tác động của fine-tune toàn bộ mạng: Val Accuracy tăng từ 93,09% (SVM) lên 95,18%, tương đương giảm gần 30% tỉ lệ lỗi còn lại, nhưng chi phí 1.137 giây cho 8 epoch, gấp 9,14 lần tổng thời gian trích đặc trưng và huấn luyện SVM.",
        "Ảnh hưởng mất cân bằng dữ liệu: Tshirts chiếm 27,75% (7.066 mẫu), gấp 6,59 lần Sunglasses 4,21% (1.073 mẫu); dù vậy Macro F1 vẫn bám sát Test Accuracy (SVM lệch 0,0032), cho thấy mô hình không thiên lệch quá mức về lớp đa số.",
    ]:
        _para(doc, item, style="List Bullet")
    _heading(doc, "4.6. Kết luận và hướng phát triển", level=2)
    _para(
        doc,
        "Fine-tuned ResNet18 (Epoch 7) là lựa chọn tối ưu khi ưu tiên độ chính xác (Val Acc 95,18%); ResNet18 + Logistic Regression hoặc SVM là lựa chọn "
        "cân bằng khi cần suy luận nhanh và chi phí thấp. Hướng phát triển: hoàn thiện đánh giá test cho mô hình fine-tune, phân tích lỗi bằng confusion matrix "
        "và classification_report từng lớp, bổ sung early stopping/Cosine Annealing và tiếp tục tăng cường dữ liệu để khắc phục quá khớp từ Epoch 8.",
    )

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
    _para(
        doc,
        "Ghi chú: mỗi thành viên đảm nhận độc lập một bài và hoàn thành 100% phần việc của mình. "
        "Nhóm không có minh chứng hoạt động nhóm nên không tính 5% tiêu chí làm việc nhóm.",
    )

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
