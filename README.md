# 261-ML — Bài tập lớn Học máy

**Học kỳ I, năm học 2026-2027** | **Khoa Khoa học và Kỹ thuật Máy tính — Trường Đại học Bách Khoa, ĐHQG-HCM**

- **Giảng viên hướng dẫn (GVHD):** Trương Vĩnh Lân
- **Nhóm thực hiện:** Nhóm 10
  - **Hồ Gia Bảo** — MSSV: `2352089` — Email: `bao.hogia2005@hcmut.edu.vn` *(Phụ trách Bài 1: Dữ liệu dạng bảng)*
  - *(Thành viên phụ trách Bài 2 bổ sung họ tên, MSSV, email và tỷ lệ đóng góp thống nhất của nhóm)*

## Bài 1: Học máy với dữ liệu dạng bảng (E-commerce Customer Churn)

Mục tiêu: xây dựng pipeline học máy truyền thống có thể cấu hình linh hoạt ở từng khâu (EDA, điền khuyết, chuẩn hóa, mã hóa danh mục, giảm chiều PCA tùy chọn), so sánh Logistic Regression / SVM / Random Forest và mở rộng mạng nơ-ron hai tầng ẩn (`MLP`).

- **Báo cáo PDF (Bài 1):** [reports/tabular/bao_cao_bai1.pdf](reports/tabular/bao_cao_bai1.pdf) (mã nguồn LaTeX tại [reports/tabular/latex/main.tex](reports/tabular/latex/main.tex)).
- **Notebook Colab:** [notebooks/01_tabular.ipynb](notebooks/01_tabular.ipynb) — [Mở trực tiếp trên Google Colab](https://colab.research.google.com/github/matchatonari/261-ML/blob/main/notebooks/01_tabular.ipynb), chọn **Runtime → Run all** (CPU). Notebook tự chuẩn bị mã nguồn, cài thư viện và tải dữ liệu công khai (không cần mount Google Drive).
- **Hướng dẫn chi tiết:** [docs/bai1_huong_dan.md](docs/bai1_huong_dan.md).
- **Nguồn dữ liệu công khai:** https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction

## Cấu trúc thư mục

- `notebooks/`: giao diện Google Colab (`01_tabular.ipynb`, `02_text.ipynb`, ...).
- `modules/`: mã nguồn xử lý Python (`tabular_experiments.py`, `tabular_view.py`, ...).
- `reports/tabular/`: toàn bộ biểu đồ `.png`, bảng số liệu `.csv` xuất ra từ code và thư mục báo cáo `latex/`.
- `features/tabular/`: đặc trưng đã biến đổi `.npy` (`X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy`, `customer_ids_*.npy` và `metadata.json`).
- `docs/`: hướng dẫn sử dụng và biên bản kiểm chứng.

## Chạy và kiểm tra Bài 1 trên máy cá nhân

Yêu cầu Python 3.12:

```sh
python -m pip install -r requirements-tabular-dev.txt
python -m modules.tabular_experiments
python check_tabular.py
python check_tabular_download.py
python build_tabular_submission.py
python -m ruff check --config ruff-tabular.toml modules/tabular_*.py check_tabular*.py build_tabular*.py
python -m ruff format --check --config ruff-tabular.toml modules/tabular_*.py check_tabular*.py build_tabular*.py
```

| Đường dẫn Bài 1 | Vai trò |
|---|---|
| `notebooks/01_tabular.ipynb` | Giao diện trình bày và chạy tự động trên Colab |
| `modules/tabular_experiments.py` | Tải dữ liệu, làm sạch, EDA, pipeline, CV, test và xuất hình ảnh / `.npy` |
| `modules/tabular_view.py` | Hiển thị bảng, biểu đồ và đóng gói kết quả trong notebook |
| `reports/tabular/latex/` | Mã nguồn báo cáo LaTeX sử dụng trực tiếp hình ảnh & CSV từ Python |
| `check_tabular.py` | Kiểm tra chống rò rỉ dữ liệu, danh mục lạ và khớp chỉ số đánh giá |
| `check_tabular_download.py` | Kiểm tra tải dữ liệu và phục hồi khi cache lỗi |
| `build_tabular_notebook.py` | Đồng bộ notebook Colab từ mã nguồn `modules/` |
| `build_tabular_submission.py` | Tạo `Bai1_LaTeX.zip` (Overleaf) và `Bai1_NopBai.zip` |
