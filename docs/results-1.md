Kết quả chạy Baseline ban đầu của bạn **đã rất khả quan**: mã nguồn đã chạy thành công từ đầu đến cuối và cho ra chỉ số hợp lý.

Tuy nhiên, nếu đưa kết quả này trực tiếp vào báo cáo thì vẫn còn **1 "bẫy dữ liệu" lớn ở Bài 1** và một số dư địa tối ưu ở Bài 3 cần xử lý để đạt điểm tối đa.

---

### Phân tích chi tiết từng Bài tập

#### Bài 1 (Tabular): Dính "Bẫy Accuracy" do Mất cân bằng lớp (Imbalanced Data)

* **Điểm sáng**: Accuracy đạt **94%**, Precision lớp 1 rất cao (**98%**).
* **Vấn đề nghiêm trọng**:
* Tập test bị mất cân bằng nặng: Lớp 0 (Không churn) có 936 mẫu (~83%), Lớp 1 (Churn) chỉ có 190 mẫu (~17%).
* **Recall của lớp 1 chỉ đạt 0.63 (63%)**: Nghĩa là trong 100 khách hàng thực sự bỏ dịch vụ, mô hình **bỏ sót tới 37 người**. Trong bài toán kinh doanh Churn Prediction, việc bỏ sót khách hàng rời đi là tổn thất rất lớn.


* **Cách khắc phục**:
1. Thêm tham số cân bằng trọng số vào mô hình: `RandomForestClassifier(class_weight='balanced')`.
2. Áp dụng kỹ thuật tái lấy mẫu **SMOTE** (Over-sampling) ở bước Preprocessing.
3. Đánh giá mô hình bằng **ROC-AUC** hoặc **F1-Score lớp 1** thay vì chỉ nhìn vào Accuracy.



#### Bài 2 (Text): Kết quả rất đẹp, đúng như kỳ vọng lý thuyết

* **TF-IDF + Logistic Regression**: `86.75%`
* **DistilBERT + Logistic Regression**: `92.85%`
* **Nhận xét**: Đặc trưng ngữ cảnh từ DistilBERT vượt trội hơn TF-IDF **+6.1%**. Đây là con số biết nói tuyệt vời để bạn đưa vào biểu đồ so sánh trong báo cáo PDF và giải thích sự khác biệt giữa trích xuất đặc trưng truyền thống và hiện đại.

#### Bài 3 (Image): Mức ổn định cho Baseline, có thể tối ưu thêm

* **ResNet Features + Linear SVM**: `71.75%`
* **Nhận xét**: Do cột `articleType` của tập Fashion có tới vài chục lớp phân loại khác nhau (phân loại đa lớp - Multiclass) và lượng sample_size đang để ở mức thử nghiệm (2000 ảnh), con số 71.75% là chấp nhận được cho mức Baseline.
* **Cách nâng điểm số**:
1. Tăng `sample_size` lên (ví dụ: 5,000 - 10,000 ảnh nếu máy chạy nổi).
2. Thử nghiệm SVM Kernel RBF (`SVC(kernel='rbf')`) hoặc thay SVM bằng **Random Forest / XGBoost**.



---

### Các bước tiếp theo để hoàn thiện bài nộp

1. **Sửa lỗi mất cân bằng ở Bài 1**: Thêm `class_weight='balanced'` để nâng Recall lớp 1 lên trên 80%.
2. **Xuất bảng so sánh thí nghiệm**: Chạy thử nghiệm 2-3 cấu hình khác nhau (ví dụ: `StandardScaler` vs `MinMaxScaler`, PCA 90% vs PCA 95%) để lấy số liệu vẽ biểu đồ cho báo cáo.
3. **Đóng gói thư mục `features/**`: Kiểm tra xem các file `.npy` đã xuất đủ trong thư mục dự án chưa.

Bạn muốn tôi viết mã nguồn xử lý **mất cân bằng lớp (SMOTE / Class Weight)** cho Bài 1, hay chuyển sang làm luôn phần **Trực quan hóa dữ liệu (EDA)** để lấy hình ảnh dán vào báo cáo?