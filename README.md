# 261-ML

Bài tập lớn Học máy, học kỳ I, năm học 2026-2027, Trường Đại học Bách Khoa - ĐHQG-HCM.

**Cần nhóm bổ sung:** mã môn học, giảng viên hướng dẫn, họ tên/MSSV/email thành viên, tỷ lệ đóng góp và liên kết Colab công khai. Không điền thông tin giả.

## Bài 1: E-commerce Customer Churn

Mục tiêu: xây dựng pipeline có cấu hình cho dữ liệu bảng, EDA, imputation, encoding, scaling, PCA tùy chọn, so sánh Logistic Regression/SVM/Random Forest và MLP hai tầng ẩn.

- Notebook: [notebooks/01_tabular.ipynb](notebooks/01_tabular.ipynb), mở trên Colab và chọn Runtime → Run all; notebook tự chuẩn bị mã nguồn, cài thư viện và tải dữ liệu; không cần mount Drive hoặc clone repo.
- Báo cáo: [reports/tabular/bao_cao_bai1.pdf](reports/tabular/bao_cao_bai1.pdf).
- Hướng dẫn: [docs/bai1_huong_dan.md](docs/bai1_huong_dan.md).
- Dữ liệu công khai: https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction

Chạy local: `pip install -r requirements-tabular.txt`, `python -m modules.tabular_experiments`, `python -m modules.tabular_report`.

## Cấu trúc

`notebooks/`: giao diện Colab; `modules/`: mã Python; `reports/tabular/`: báo cáo, EDA và số liệu; `features/tabular/`: đặc trưng `.npy`; `docs/`: hướng dẫn. Các file bài 2/3 có sẵn được giữ nguyên.

## Phát triển và kiểm chứng Bài 1

Dùng Python 3.12. Từ thư mục chứa README:

```sh
python -m pip install -r requirements-tabular-dev.txt
python -m modules.tabular_experiments
python check_tabular.py
python -m modules.tabular_report
python build_tabular_notebook.py
python -m ruff check --config ruff-tabular.toml modules/tabular_*.py check_tabular.py build_tabular_notebook.py
python -m ruff format --check --config ruff-tabular.toml modules/tabular_*.py check_tabular.py build_tabular_notebook.py
```

`requirements-tabular.txt` dành cho chạy bài; file `-dev` bổ sung công cụ tạo notebook và kiểm tra phong cách. Cấu hình Ruff chỉ dùng cho Bài 1.

| Đường dẫn Bài 1 | Vai trò |
|---|---|
| `notebooks/01_tabular.ipynb` | Giao diện trình bày và chạy bài |
| `modules/tabular_experiments.py` | Làm sạch, EDA, pipeline và đánh giá |
| `modules/tabular_view.py` | Hiển thị trong notebook |
| `modules/tabular_report.py` | Tạo báo cáo PDF |
| `check_tabular.py` | Kiểm tra preprocessing và kết quả lưu |
| `build_tabular_notebook.py` | Tạo notebook và ZIP mã nguồn đồng bộ |
| `reports/tabular/` | Số liệu, biểu đồ và báo cáo |
| `features/tabular/` | Đặc trưng, nhãn và ID để nộp bài |

Xem [biên bản kiểm chứng](docs/bai1_kiem_chung.md) để biết phạm vi đã chạy và giới hạn còn lại.

Trước khi công bố: bổ sung thông tin thật của nhóm/GVHD ở đầu README và link Colab công khai. Giữ `bai1_source.zip` đồng bộ bằng script build. Dữ liệu tải về, cache và thư mục kiểm chứng cục bộ được bỏ qua; các đặc trưng Bài 1 được giữ để phục vụ yêu cầu nộp bài.

## Mở Bài 1 trên Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matchatonari/261-ML/blob/bai1-tabular-submission/notebooks/01_tabular.ipynb)

Mở liên kết trên và chọn **Runtime → Run all**. Không cần upload dữ liệu hoặc mã nguồn. Link hiện trỏ tới nhánh `bai1-tabular-submission`; cập nhật sang nhánh mặc định sau khi merge.
