# Bài 1: Dữ liệu dạng bảng (E-commerce Customer Churn)

## 1. Kiến trúc tách biệt Code và Báo cáo
- **Phần Python (`modules/tabular_experiments.py`, `modules/tabular_view.py`):** viết ngắn gọn, tuần tự, dễ đọc; chỉ thực hiện làm sạch dữ liệu, chạy EDA, huấn luyện/đánh giá 10 cấu hình Pipeline, xuất toàn bộ biểu đồ `.png`, bảng `.csv` vào `reports/tabular/` và mảng đặc trưng `.npy` vào `features/tabular/`. **Không nhúng văn bản báo cáo PDF vào trong code Python.**
- **Phần Báo cáo (`reports/tabular/latex/main.tex`):** sử dụng trực tiếp các hình ảnh `.png` và bảng số liệu `.tex` được đồng bộ tự động bởi `reports/tabular/latex/update_assets.py`.

## 2. Chạy trên Google Colab
1. Mở [Google Colab](https://colab.research.google.com/), chọn **Upload notebook** và tải lên `notebooks/01_tabular.ipynb`.
2. Chọn **Runtime → Run all** (chỉ cần CPU).
3. Notebook tự khôi phục module Python, cài `requirements-tabular.txt`, tải bộ dữ liệu từ Kaggle công khai (không mount Google Drive), hiển thị EDA + kết quả đánh giá và xuất gói `bai1_outputs.zip`.

## 3. Chạy trên máy cá nhân (Local)
Từ thư mục gốc dự án:
```sh
python -m pip install -r requirements-tabular-dev.txt
python -m modules.tabular_experiments
python check_tabular.py
python build_tabular_submission.py
```

Lệnh `python build_tabular_submission.py` sẽ tự động:
1. Kiểm tra tính toàn vẹn của kết quả (`check_tabular.py`).
2. Tạo lại `notebooks/01_tabular.ipynb` đồng bộ với `modules/`.
3. Đồng bộ biểu đồ `.png` và bảng `.tex` mới nhất sang `reports/tabular/latex/`.
4. Xuất `Bai1_LaTeX.zip` (upload thẳng lên Overleaf chọn trình biên dịch **XeLaTeX** để lấy PDF báo cáo).
5. Xuất `Bai1_NopBai.zip` gồm đầy đủ `notebooks/`, `modules/`, `reports/tabular/` và `features/tabular/`.

## 4. Các quyết định kỹ thuật chính
- Chuẩn hóa các nhãn danh mục đồng nghĩa (`Phone -> Mobile Phone`, `CC -> Credit Card`, `COD -> Cash on Delivery`, `Mobile -> Mobile Phone`) và lọc bỏ 557 dòng trùng lặp trước khi chia tập `train/test` (80/20, phân tầng theo `Churn`, `seed=42`).
- Đưa `CityTier` và `Complain` vào nhóm biến phân loại (One-Hot Encoding).
- Đặt toàn bộ `SimpleImputer` (kèm `add_indicator=True`), `StandardScaler`/`MinMaxScaler`, `OneHotEncoder` và `PCA` vào trong `sklearn.pipeline.Pipeline` để chỉ học tham số trên phần train của từng fold.
- Thử nghiệm 10 cấu hình tách biệt từng yếu tố (`Dummy`, `LR_standard`, `LR_minmax`, `LR_mean`, `LR_PCA95`, `LR_PCA90`, `SVM_C1`, `SVM_C10`, `RandomForest`, `MLP_64_32`), chọn mô hình truyền thống tốt nhất theo `CV F1` trước khi đánh giá một lần trên `test`.
