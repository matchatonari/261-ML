"""Generate a Vietnamese PDF from measured experiment outputs."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_report(root="."):
    root = Path(root)
    out = root / "reports" / "tabular"
    a = json.loads((out / "audit.json").read_text())
    cv = pd.read_csv(out / "cross_validation.csv")
    test = pd.read_csv(out / "test_results.csv")
    importance = pd.read_csv(out / "importance.csv")
    fonts = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    font = next((p for p in fonts if p.exists()), None)
    if font is None:
        raise RuntimeError("Install fonts-dejavu-core to render Vietnamese.")
    pdfmetrics.registerFont(TTFont("VN", str(font)))
    styles = getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName = "VN"
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 14
    story = []

    def p(text, style="BodyText"):
        story.append(Paragraph(escape(text), styles[style]))
        story.append(Spacer(1, 7))

    def chart(name, width=470, height=180):
        story.append(Image(str(out / name), width=width, height=height))

    def table(frame):
        data = [list(frame.columns)] + [
            [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
            for row in frame.itertuples(index=False, name=None)
        ]
        t = Table(data, repeatRows=1, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), "VN"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dcebf0")),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.grey),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 12))

    p("BÀI 1: DỰ ĐOÁN KHÁCH HÀNG RỜI BỎ", "Title")
    p("Học máy - Học kỳ I, năm học 2026-2027", "Heading2")
    p(
        "Bản báo cáo kỹ thuật từ kết quả chạy thực tế. Nhóm cần bổ sung mã môn học, GVHD, họ tên, MSSV, email và bảng đóng góp đã thống nhất trước khi nộp."
    )
    p("1. Bài toán và dữ liệu", "Heading1")
    p(
        "Dự đoán Churn=1 (rời bỏ) từ thông tin khách hàng thương mại điện tử. Dataset do ankitverma2010 công bố trên Kaggle, được chọn theo bảng phân công. Không có xác minh độc lập về đơn vị thu thập, thời điểm đo từng biến hoặc tính đại diện; đây là thí nghiệm học thuật, chưa phải hệ thống triển khai."
    )
    p(
        f"Dữ liệu gốc có {a['raw_rows']} dòng, 20 cột (mã khách hàng, nhãn và 18 biến đầu vào), {a['missing_cells']} ô thiếu. Có biến phân loại và giá trị thiếu tự nhiên, phù hợp hai điều kiện của đề. Cần xác nhận với giảng viên về kích thước mẫu và không trùng dataset nhóm khác."
    )
    chart("overview.png")
    p("2. Làm sạch và thiết kế đánh giá", "Heading1")
    p(
        f"Có {a['raw_duplicates_without_id']} dòng trùng khi bỏ CustomerID. Chuẩn hóa các tên đồng nghĩa Phone/Mobile Phone, CC/Credit Card, COD/Cash on Delivery và Mobile/Mobile Phone. Sau đó bỏ {a['duplicate_rows_removed_after_normalization']} dòng trùng đầu vào và {a['conflicting_rows_removed']} dòng thuộc nhóm nhãn mâu thuẫn. Còn {a['clean_rows']} dòng; train {a['train_rows']}, test {a['test_rows']}. Các giả định gộp tên cần được rà soát với từ điển dữ liệu."
    )
    p(
        "Bỏ CustomerID để tránh học quy luật mã định danh. Chia stratified 80/20, seed=42. EDA phân phối biến và liên hệ với nhãn chỉ dùng train; thống kê toàn bộ dữ liệu chỉ phục vụ kiểm tra cấu trúc, thiếu và trùng. Không có hai dòng đầu vào giống hệt nhau giữa train/test. Gần trùng và phụ thuộc chưa quan sát vẫn có thể tồn tại."
    )
    story.append(PageBreak())
    p("3. EDA trên tập huấn luyện", "Heading1")
    chart("distributions.png", 470, 360)
    missing = pd.read_csv(out / "missing.csv", index_col=0).iloc[:, 0]
    p(
        "Các cột thiếu: "
        + ", ".join(f"{k} ({v})" for k, v in missing[missing > 0].items())
        + ". Không xóa hàng thiếu; median/mean được học riêng trong từng fold. Thêm chỉ báo thiếu cho biến số."
    )
    p(
        f"Tỷ lệ rời bỏ trong train là {a['train_churn_rate']:.2%}. Accuracy đơn lẻ dễ gây hiểu nhầm. Dùng F1 lớp rời bỏ để chọn cấu hình; báo cáo thêm precision, recall, balanced accuracy, ROC-AUC và average precision (AP). AP là tổng precision có trọng số theo tăng recall, không gọi là diện tích hình thang PR-AUC."
    )
    p(
        "Các biến đếm và tiền có phân phối lệch. Đếm ngoại lai theo 1,5 IQR được lưu trong iqr_outliers.csv. Giữ lại các giá trị này vì chưa có bằng chứng là lỗi đo; không loại khách hàng có hành vi hiếm chỉ vì vượt ngưỡng thống kê."
    )
    story.append(PageBreak())
    p("4. Liên hệ biến và tiền xử lý", "Heading1")
    chart("correlation.png", 390, 347)
    corr = pd.read_csv(out / "correlation.csv", index_col=0).drop(index="Churn", columns="Churn")
    pairs = [
        (abs(corr.iloc[i, j]), corr.index[i], corr.columns[j], corr.iloc[i, j])
        for i in range(len(corr))
        for j in range(i)
    ]
    pairs.sort(reverse=True)
    p(
        "Ba cặp tương quan Pearson lớn nhất theo trị tuyệt đối: "
        + "; ".join(f"{x[1]} / {x[2]}: {x[3]:.3f}" for x in pairs[:3])
        + ". Tương quan đôi không phải kiểm định đầy đủ đa cộng tuyến và không chứng minh quan hệ nhân quả. PCA là lựa chọn giảm chiều được thử nghiệm, không mặc định luôn có lợi."
    )
    p(
        "Biến số: imputation median hoặc mean, thêm chỉ báo thiếu, StandardScaler hoặc MinMaxScaler với feature_range=(-1,1). Biến danh mục (gồm CityTier và Complain): mode imputation và one-hot, bỏ qua nhãn chưa thấy. Tất cả bước học tham số nằm trong sklearn Pipeline; không fit imputer, scaler, encoder hoặc PCA trên test."
    )
    p(
        "Bảng tỷ lệ churn theo từng nhóm được lưu ở category_*.csv để kiểm tra Gender, thiết bị, thanh toán, danh mục hàng, hôn nhân, CityTier và Complain. Các liên hệ nhãn không đủ để kết luận tác động. Đặc biệt Complain, Tenure và DaySinceLastOrder cần có thời điểm quan sát trước cửa sổ dự đoán; dataset không đủ thông tin để xác minh điều này."
    )
    story.append(PageBreak())
    p("5. Thí nghiệm và lựa chọn cấu hình", "Heading1")
    p(
        "Chạy stratified 3-fold CV trên train. LR và SVM dùng class_weight=balanced, RF dùng 200 cây, min_samples_leaf=2 và class_weight=balanced. SVM dùng kernel RBF với C=1 hoặc 10. PCA thử mức 90% và 95% phương sai. LR_PCA95_mean thay đổi đồng thời imputation và PCA, nên không diễn giải chênh lệch như tác động riêng của PCA."
    )
    table(cv[["model", "cv_f1", "cv_f1_std", "cv_ap", "cv_auc"]])
    winner = test.iloc[0]["model"]
    p(
        f"Chọn {winner} làm mô hình truyền thống bằng CV F1, trước khi xem kết quả test. Độ lệch chuẩn là độ phân tán giữa ba fold, không phải khoảng tin cậy. Các cấu hình đầy đủ, thời gian và cảnh báo hội tụ nằm trong cross_validation.csv."
    )
    p(
        "MLP gồm hai tầng ẩn 64 và 32 nút, ReLU, Adam, learning rate=0,001, batch=128, L2 alpha=0,001, tối đa 250 epoch. Mạng học trọng số qua backpropagation trên đầu vào đã mã hóa. Đây là phần mở rộng mạng nơ-ron nhiều tầng bằng scikit-learn, không phải pretrained model. Không dùng early stopping để tránh fit tiền xử lý lên tập validation nội bộ. MLP không dùng class weighting trong thí nghiệm này; đây là hạn chế của phép so sánh."
    )
    chart("mlp_loss.png", 470, 180)
    p(
        f"Tổng số cảnh báo hội tụ trong CV: {int(cv.convergence_warnings.sum())}; khi fit cuối: {int(test.convergence_warnings.sum())}. Nếu có, mô hình đã chạm giới hạn lặp và kết quả không chứng minh tối ưu hóa hoàn toàn hội tụ."
    )
    story.append(PageBreak())
    p("6. Kết quả trên tập test giữ riêng", "Heading1")
    table(test[["model", "accuracy", "precision", "recall", "f1"]])
    table(test[["model", "balanced_accuracy", "roc_auc", "average_precision"]])
    best, mlp, dummy = [test.iloc[i] for i in range(3)]
    p(
        f"{winner}: F1={best.f1:.4f}; MLP: F1={mlp.f1:.4f}; chênh lệch F1 (MLP - truyền thống)={mlp.f1 - best.f1:+.4f}. Dummy đạt accuracy={dummy.accuracy:.4f} nhưng F1={dummy.f1:.4f}, cho thấy vì sao không nên dùng accuracy làm tiêu chí duy nhất."
    )
    p(
        "Ngưỡng dự đoán mặc định: xác suất 0,5, hoặc decision_function=0 đối với SVM. Không chỉnh ngưỡng trên test. Các file predictions_*.csv lưu dự đoán từng khách hàng để kiểm tra lại confusion matrix và tính metric."
    )
    story.append(
        Table(
            [
                [
                    Image(str(out / f"confusion_{winner}.png"), width=225, height=225),
                    Image(str(out / "confusion_MLP_64_32.png"), width=225, height=225),
                ]
            ]
        )
    )
    p(
        "Các biến có mức giảm F1 lớn nhất khi hoán vị trên test: "
        + ", ".join(f"{r.feature} ({r.mean:.3f})" for r in importance.head(5).itertuples())
        + ". Permutation importance chỉ dùng giải thích sau đánh giá, không dùng chọn lại mô hình; biến tương quan có thể chia sẻ độ quan trọng."
    )
    p("7. Kết luận và giới hạn", "Heading1")
    p(
        "Pipeline đáp ứng EDA, imputation, encoding, scaling, giảm chiều tùy chọn, nhiều mô hình và lưu đặc trưng .npy. So sánh này áp dụng cho một dataset, một lần chia và ngân sách cấu hình hữu hạn. Chưa chứng minh mô hình tốt nhất trên dữ liệu thực tế hoặc qua thời gian. Hướng tiếp theo: đánh giá theo thời gian nếu có timestamp, kiểm tra gần trùng, cân bằng loss cho MLP và chọn ngưỡng theo chi phí trên validation riêng."
    )
    story.append(PageBreak())
    p("8. Tái lập và thông tin nộp bài", "Heading1")
    p(
        "Mở notebooks/01_tabular.ipynb bằng Google Colab, chọn Runtime > Run all. Notebook tự khôi phục mã nguồn đi kèm, cài thư viện và tải dataset công khai, không mount Drive và xuất PDF, CSV, hình, đặc trưng .npy. Code module tương ứng nằm trong modules/. Lệnh local: python -m modules.tabular_experiments; sau đó gọi build_report() từ modules.tabular_report."
    )
    p(
        "Các đặc trưng lưu theo pipeline truyền thống đã chọn, fit chỉ trên train. metadata.json ghi tên cột, mô hình, seed và nguồn. Các file customer_ids_train.npy và customer_ids_test.npy giữ đúng thứ tự hàng. Đây là đặc trưng tabular đã mã hóa/biến đổi, không gọi là embedding văn bản."
    )
    p("SHA-256 của ZIP dữ liệu: " + a["sha256"])
    p("Phiên bản thực tế: " + (out / "versions.json").read_text())
    p(
        "Nhóm cần điền thông tin thật, không dùng bảng dưới đây như bằng chứng đóng góp đã hoàn thành."
    )
    table(
        pd.DataFrame(
            [
                ["Chưa cung cấp", "EDA và tiền xử lý", "Chưa xác nhận"],
                ["Chưa cung cấp", "Mô hình và đánh giá", "Chưa xác nhận"],
                ["Chưa cung cấp", "Báo cáo và kiểm thử", "Chưa xác nhận"],
            ],
            columns=["Thành viên", "Phần việc cần xác nhận", "Tỷ lệ đóng góp"],
        )
    )
    p("Nguồn", "Heading1")
    p(
        "Đặc tả MLAssignment_VNv2.pdf, mục 4.1, 5 và 7; BTL ML Dashboard.xlsx, các hàng Bài 1. Dataset: https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction"
    )
    p(
        "Tài liệu API: https://scikit-learn.org/stable/modules/compose.html ; https://scikit-learn.org/stable/modules/neural_networks_supervised.html ; https://scikit-learn.org/stable/modules/model_evaluation.html"
    )

    def footer(canvas, doc):
        canvas.setFont("VN", 8)
        canvas.drawString(42, 25, "Bài 1 - E-commerce Customer Churn")
        canvas.drawRightString(553, 25, str(doc.page))

    path = out / "bao_cao_bai1.pdf"
    SimpleDocTemplate(
        str(path), pagesize=(595, 842), leftMargin=42, rightMargin=42, topMargin=38, bottomMargin=42
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    return path


if __name__ == "__main__":
    print(build_report())
