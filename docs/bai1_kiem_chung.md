# Kiểm chứng Bài 1 — 23/11/2026

## Phạm vi và mốc đối chiếu

Chỉ kiểm tra Bài 1 trong `261-ML-main/261-ML-main`. Đối chiếu nội dung với `261-ML-main.zip`: bốn file có sẵn đã thay đổi là `.gitignore`, `README.md`, `modules/tabular_pipeline.py`, `notebooks/01_tabular.ipynb`; phần thí nghiệm, hiển thị, báo cáo và kiểm tra tabular được bổ sung. ZIP không cung cấp lịch sử tác giả.

## Đối chiếu đề bài

| Yêu cầu | Bằng chứng / trạng thái |
|---|---|
| Dữ liệu có missing và categorical | 1.856 ô thiếu; có biến danh mục trong dữ liệu gốc |
| EDA | Thống kê train, phân phối, tương quan, IQR, nhóm danh mục |
| Scaling cấu hình được | StandardScaler, MinMaxScaler với feature_range |
| PCA cấu hình được | passthrough, 90%, 95% phương sai |
| So sánh mô hình | LR, SVM, RF qua 3-fold CV; thêm MLP và Dummy |
| Tham số và kết quả | 9 cấu hình trong cross_validation.csv |
| Báo cáo PDF | Đã sinh lại, render và xem bố cục 6 trang |
| Đặc trưng nộp kèm | X/y/CustomerID train/test và metadata trong features/tabular |
| Colab, dữ liệu công khai | Notebook chứa gói mã nguồn tự khôi phục và tải dữ liệu Kaggle tự động |
| Run all trên Colab | Chưa kiểm chứng trực tiếp trên Colab; không tuyên bố đạt hoàn toàn |
| Dataset không trùng nhóm, cỡ mẫu được chấp nhận | Cần xác nhận bên ngoài code |
| Thông tin nhóm/GVHD, đóng góp, link công khai | Chưa được cung cấp đầy đủ |

## Kiểm tra đã chạy

- Chạy lại toàn bộ 9 cấu hình trong `.tabular-verification/`, dùng dữ liệu ZIP có sẵn.
- So sánh bảng CV và test với kết quả cũ: khớp ở rtol=1e-10, atol=1e-12; bỏ qua thời gian chạy.
- Tất cả mảng .npy của Bài 1 khớp lần chạy lại.
- `check_tabular.py`: PASS; kiểm tra imputation chỉ fit train, danh mục lạ/giá trị thiếu, tính lại metric, thứ tự ID và nhãn, đặc trưng hữu hạn, ID train/test không giao nhau.
- Ruff lint và format cho sáu file Python Bài 1: PASS.
- Notebook được tạo lại từ builder, kiểm tra schema và cú pháp cell Python; ZIP mã nguồn đồng bộ với module hiện tại.

| Mô hình | Accuracy | F1 | Recall |
|---|---:|---:|---:|
| RandomForest | 0.958621 | 0.880682 | 0.922619 |
| MLP_64_32 | 0.954680 | 0.865497 | 0.880952 |
| Dummy | 0.834483 | 0 | 0 |

## Giới hạn diễn giải

Đây là tái lập trên môi trường hiện tại, không phải xác nhận mọi môi trường. Notebook đã được chuyển sang dạng tự chứa mã nguồn; không cần URL GitHub hoặc upload ZIP/dataset. Chưa kiểm tra trực tiếp giao diện Colab. Dedupe và chuẩn hóa danh mục thực hiện trước chia tập; thời điểm đo các biến, dữ liệu gần trùng và khả năng khái quát ra thực tế chưa được xác minh. LR_PCA95_mean thay đồng thời PCA và imputation nên không tách riêng được tác động. Điểm cộng MLP/GitHub do giảng viên quyết định.

## Chuẩn bị GitHub

Đã thống nhất format/import, bổ sung requirements phát triển, sửa mô tả notebook trong PDF, thêm link nguồn dữ liệu và hướng dẫn kiểm tra. Giữ lại file backup trên máy nhưng bỏ qua trong Git. Không thay đổi code/notebook Bài 2–3. Chưa tạo commit hoặc push; thư mục hiện tại không chứa lịch sử Git. Cần bổ sung thông tin nhóm và URL repo/Colab thật trước khi công bố.

## Cập nhật notebook nộp bài tự chạy

Đã thực thi tuần tự toàn bộ cell Python của notebook trong một thư mục trống, dùng môi trường Python local đã cài dependencies. Notebook tự khôi phục mã nguồn nhúng, tải ZIP dữ liệu thực từ Kaggle, chạy 9 cấu hình, hiển thị bảng/biểu đồ và tạo PDF cùng ZIP kết quả: PASS. Không sử dụng dataset có sẵn của repo. Chưa kiểm thử trực tiếp nhánh cài pip và tải file của giao diện Google Colab.

Mã nguồn nhúng và ZIP phụ được đối chiếu byte với module hiện tại. Notebook không còn files.upload(). Gói Bai1_NopBai.zip chứa riêng Bài 1 theo cấu trúc notebooks/modules/reports/features; cần điền thông tin nhóm thật trước khi nộp chính thức.
