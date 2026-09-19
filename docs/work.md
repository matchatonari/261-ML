Đoạn code vừa rồi chỉ mới là **Baseline / Pipeline mẫu đơn giản nhất (MVP)** để kiểm tra xem luồng chạy từ tải dữ liệu, tiền xử lý, trích xuất đặc trưng cho đến khi in ra kết quả có bị lỗi (bug) hay không.

Nếu chỉ nộp đoạn code đó, bài làm sẽ mới chỉ đáp ứng mức "chạy được" chứ **chưa đủ để đạt điểm cao** theo rubric chấm điểm của giảng viên.

Để hoàn thiện bài tập lớn và tối ưu hóa điểm số (đặc biệt là phần *Chất lượng phân tích và thí nghiệm 25%* và *Điểm thưởng 10%*), khối lượng công việc thực tế bạn cần triển khai gồm:

---

### 1. Phân tích khám phá dữ liệu (EDA - Bắt buộc)

Trước khi đưa vào pipeline, bạn phải làm sạch và hiểu dữ liệu qua biểu đồ (Seaborn/Matplotlib):

* **Tabular**: Trực quan hóa tỷ lệ mất cân bằng lớp (Imbalanced Data) của cột target `Churn`, vẽ Heatmap tương quan giữa các đặc trưng, biểu đồ phân phối giá trị khuyết (Missing Values Pattern).
* **Text**: Thống kê phân phối độ dài văn bản (số lượng từ/câu), vẽ Word Cloud cho từng nhóm nhãn, tần suất xuất hiện của các từ top-k.
* **Image**: Trực quan hóa số lượng ảnh của từng lớp sản phẩm (`articleType`), hiển thị mẫu ảnh ngẫu nhiên, kiểm tra sự chênh lệch về kích thước/kênh màu.

---

### 2. Thử nghiệm đa dạng cấu hình (Grid Search & Model Benchmark)

Yêu cầu cốt lõi của đề bài là **cho phép cấu hình linh hoạt** các bước và so sánh hiệu quả giữa các lựa chọn:

| Bài tập | Kỹ thuật cần thử nghiệm & So sánh |
| --- | --- |
| **Bài 1 (Tabular)** | • **Imputation**: `SimpleImputer` (Mean/Median) vs `KNNImputer`.<br>

<br>• **Scaling**: `StandardScaler` vs `MinMaxScaler`.<br>

<br>• **PCA**: Giữ 90%, 95% hay 99% phương sai.<br>

<br>• **Model**: Logistic Regression, SVM, Random Forest, XGBoost / LightGBM. |
| **Bài 2 (Text)** | • **Feature**: Bag-of-Words vs TF-IDF (thay đổi `ngram_range=(1,1)` vs `(1,2)`) vs BERT Embedding.<br>

<br>• **Model**: Naive Bayes, Linear SVM, Logistic Regression. |
| **Bài 3 (Image)** | • **Feature Extractor**: So sánh giữa ResNet50, EfficientNet-B0 và Vision Transformer (ViT).<br>

<br>• **Model**: SVM (Linear vs RBF kernel), Random Forest, k-NN. |

---

### 3. Huấn luyện Deep Learning End-to-End (+5% Điểm thưởng)

Kỹ thuật trích xuất đặc trưng bằng ResNet/DistilBERT ở trên thực chất chỉ là dùng mô hình học sâu **làm Feature Extractor** (không cập nhật trọng số của mạng).

Để lấy trọn **5% điểm thưởng Deep Learning**, bạn cần dựng vòng lặp huấn luyện thực sự (`train_loop` với PyTorch):

* Fine-tune toàn bộ các tầng của BERT / ResNet trên tập dữ liệu.
* Cấu hình Learning Rate, Optimizer (AdamW), Loss Function (CrossEntropyLoss), Schedulers.
* Thêm Data Augmentation cho dữ liệu ảnh (xoay ảnh, lật ảnh, đổi màu).
* Quá trình này mới chính là phần "huấn luyện lâu và tốn tài nguyên GPU" thực sự.

---

### 4. Đánh giá & Phân tích lỗi sâu (Error Analysis)

Không chỉ in ra độ chính xác (Accuracy), báo cáo PDF cần phân tích:

* Vẽ **Confusion Matrix** (Ma trận nhầm lẫn) để xem mô hình hay đoán sai ở lớp nào nhất.
* So sánh các chỉ số **Precision, Recall, F1-Score** (đặc biệt quan trọng khi dữ liệu bị mất cân bằng lớp).
* **Phân tích ví dụ sai (Qualitative Analysis)**: Đưa ra hình ảnh/văn bản cụ thể mà mô hình dự đoán sai và giải thích lý do (do ảnh bị mờ, do nhận xét mang tính mỉa mai/sarcasm,...).

---

Bước tiếp theo bạn muốn thực hiện phần nào trước?

* **Lựa chọn A**: Viết mã nguồn vẽ **Báo cáo EDA hoàn chỉnh** (biểu đồ, thống kê) cho cả 3 bài.
* **Lựa chọn B**: Dựng kịch bản **GridSearch / Cross-Validation** để tự động thử nghiệm nhiều cấu hình pipeline và xuất ra bảng so sánh kết quả.
* **Lựa chọn C**: Viết đoạn code **Fine-tune Deep Learning End-to-End với PyTorch** để lấy +5% điểm thưởng.