# Biên bản kiểm chứng Bài 1 — Cập nhật 25/11/2026

## 1. Tóm tắt thay đổi kiến trúc
- Loại bỏ `modules/tabular_report.py` và phụ thuộc `reportlab` khỏi code Python: phần code chỉ đảm nhiệm tính toán thực nghiệm, xuất hình ảnh `.png`, bảng `.csv` và mảng đặc trưng `.npy`; báo cáo được biên tập độc lập bằng LaTeX tại `reports/tabular/latex/`.
- Viết lại `modules/tabular_experiments.py` và `modules/tabular_view.py` theo phong cách tường minh, dễ đọc cho người mới học Học máy.
- Chuẩn hóa bảng thực nghiệm thành **10 cấu hình tách biệt từng biến kiểm soát**: tách riêng `LR_mean` (so sánh Mean vs Median imputation) và `LR_PCA95` (so sánh thuần túy PCA 95% vs PCA 90% vs không PCA).
- Bổ sung 3 biểu đồ trực quan mới phục vụ báo cáo LaTeX: `categorical_churn.png`, `cv_comparison.png` và `feature_importance.png`.

## 2. Đối chiếu yêu cầu đề bài (Bài 1)

| Yêu cầu đề bài | Trạng thái & Minh chứng |
|---|---|
| Tập dữ liệu có missing & categorical | 1.856 ô thiếu ở 7 cột số; 7 cột phân loại tự nhiên |
| Phân tích EDA & hình ảnh | `overview.png`, `distributions.png`, `categorical_churn.png`, `correlation.png` |
| Cấu hình Scaling | `StandardScaler` vs `MinMaxScaler(feature_range=(-1, 1))` |
| Cấu hình Imputation | `median` vs `mean` (biến số, kèm `add_indicator=True`), `most_frequent` (biến danh mục) |
| Cấu hình giảm chiều PCA | Không dùng PCA vs `PCA(0.95)` vs `PCA(0.90)` |
| So sánh mô hình truyền thống & học sâu | Logistic Regression, SVM ($C=1, 10$), Random Forest, MLP `(64, 32)` và Dummy |
| Xuất đặc trưng `.npy` | `X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy`, `customer_ids_*.npy`, `metadata.json` |
| Colab `Runtime -> Run all` độc lập | Notebook tự khôi phục `modules/`, cài thư viện và tải dữ liệu từ Kaggle (không mount Drive) |
| Báo cáo PDF độc lập bằng LaTeX | `reports/tabular/latex/main.tex` + gói `Bai1_LaTeX.zip` sẵn sàng biên dịch XeLaTeX/Overleaf |
| Thông tin nhóm / GVHD / link Colab | Cần điền thông tin chính thức vào `thong_tin.tex`, `main.tex` và `README.md` trước khi nộp |

## 3. Kết quả kiểm tra tự động
- `python -m modules.tabular_experiments`: PASS (`RandomForest` đạt `CV F1 = 0.7999`, `Test F1 = 0.8807`, `Recall = 0.9226`, `ROC-AUC = 0.9840`; `MLP_64_32` đạt `Test F1 = 0.8655`; 0 cảnh báo hội tụ).
- `python check_tabular.py`: PASS (imputation chỉ học trên train, xử lý nhãn lạ/giá trị thiếu, khớp toàn bộ metric đã lưu, khớp thứ tự ID/nhãn, không giao nhau giữa train và test).
- `python check_tabular_download.py`: PASS (6/6 test kiểm tra cache hợp lệ, phục hồi cache lỗi, giới hạn retry).
- Ruff lint & format: PASS.
