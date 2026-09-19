**Rất dễ**, đặc biệt là khi bạn đã tổ chức mã nguồn theo cấu trúc mô-đun (modular pipeline) như đã dựng ở các bước trước.

Về bản chất, các bước xử lý chính (Pipeline, Imputation, Scaling, TF-IDF, BERT, ResNet) hoàn toàn không thay đổi. Khi đổi sang bộ dữ liệu mới, bạn chỉ cần điều chỉnh **3 đến 4 dòng cấu hình đầu vào** cho mỗi bài:

---

### 1. Sự thay đổi cụ thể khi đổi dataset ở từng bài

* **Bài 1 (Tabular):**
* **Cần sửa:** Đường dẫn file dữ liệu mới, tên cột mục tiêu (`target`), và khai báo lại danh sách cột dạng số (`num_cols`) / dạng chữ (`cat_cols`).
* **Giữ nguyên:** Toàn bộ `Pipeline`, `ColumnTransformer`, `KNNImputer`, `StandardScaler`, `PCA` và mô hình phân loại.


* **Bài 2 (Text):**
* **Cần sửa:** Đường dẫn file CSV mới, tên cột chứa đoạn văn bản (ví dụ: `review_text`, `comment`, `content`) và cột nhãn phân loại.
* **Giữ nguyên:** Toàn bộ luồng trích xuất `TfidfVectorizer`, mô hình `DistilBERT`, logic lưu file `.npy` và mô hình phân loại.


* **Bài 3 (Image):**
* **Cần sửa:** Thư mục chứa ảnh mới và cột nhãn phân loại trong file metadata (CSV).
* **Giữ nguyên:** Kích thước resize ảnh ($224 \times 224$), mạng `ResNet50` trích xuất đặc trưng, logic lưu file `.npy` và mô hình `SVM`.



---

### 2. Lưu ý quan trọng từ quy định đề bài khi chọn dữ liệu mới

Nếu bạn đổi sang bộ dữ liệu khác, chỉ cần đảm bảo dữ liệu mới **thỏa mãn các ràng buộc bắt buộc** của môn học:

1. **Tabular**: Phải chứa giá trị thiếu (`missing value`) và chứa biến định tính (`categorical value`).


2. **Text**: Phải có độ đa dạng về nhãn phân loại hoặc chủ đề.


3. **Image**: Số lượng ảnh đủ lớn và kích thước phù hợp để xử lý trên máy/Colab.


4. **Không trùng lập**: Không chọn trùng tập dữ liệu với các nhóm khác trong lớp.



---

Bạn đang muốn đổi sang bộ dữ liệu nào cụ thể (thuộc chủ đề khác hay dataset khác trên Kaggle)? Hãy gửi link hoặc tên dataset đó, tôi sẽ chỉnh lại đúng các tên cột và đường dẫn trong bộ code mẫu cho bạn ngay lập tức.